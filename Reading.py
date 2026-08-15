import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from fpdf import FPDF

mp_face_mesh   = mp.solutions.face_mesh
mp_face_detect = mp.solutions.face_detection

LEFT_IRIS        = [474, 475, 476, 477]
RIGHT_IRIS       = [469, 470, 471, 472]
LEFT_EYE_CORNER  = 33
RIGHT_EYE_CORNER = 263

LEFT_EYE_EAR  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

WARMUP_FRAMES = 30  

EAR_BLINK_THRESH = 0.15  
VEL_LEFT_THRESH  = -0.001 


# ═══════════════════════════════════════════════════════════════════════
#  KALMAN FILTER — 1D constant-velocity model
# ═══════════════════════════════════════════════════════════════════════
class KalmanFilter1D:
    def __init__(self, process_noise=1e-4, measurement_noise=1e-2):
        self.x = np.array([0.5, 0.0])
        self.P = np.eye(2) * 0.1

        self.F = np.array([[1, 1],
                           [0, 1]])
        self.H = np.array([[1, 0]])
        self.Q = np.eye(2) * process_noise
        self.R = np.array([[measurement_noise]])
        self.initialized = False

    def update(self, z):
        if not self.initialized:
            self.x[0] = z
            self.initialized = True
            return z

        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        y  = z - (self.H @ x_pred)[0]
        S  = (self.H @ P_pred @ self.H.T)[0, 0] + self.R[0, 0]
        K  = (P_pred @ self.H.T) / S

        self.x = x_pred + K.flatten() * y
        self.P = (np.eye(2) - np.outer(K.flatten(), self.H)) @ P_pred

        return float(self.x[0])

    def reset(self, z):
        """Re-seed filter to a known position (used after warm-up)."""
        self.x[0] = z
        self.x[1] = 0.0
        self.P = np.eye(2) * 0.1
        self.initialized = True

    @property
    def velocity(self):
        return float(self.x[1])


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE LAYER — iris + eye corners + EAR
# ═══════════════════════════════════════════════════════════════════════
def get_ear(lm, eye_indices):
    pts = [(lm[i].x, lm[i].y) for i in eye_indices]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (A + B) / (2.0 * C + 1e-6)


def get_stable_eye_ratio(lm):
    """
    Head-stable iris ratio. Returns ~0.5 when centered.
    Falls back gracefully when EAR is low (glasses/occlusion).
    Also returns the minimum EAR so callers can gate on blink detection.
    """
    l_ear = get_ear(lm, LEFT_EYE_EAR)
    r_ear = get_ear(lm, RIGHT_EYE_EAR)

    l_corner = lm[33].x
    r_corner = lm[263].x

    l_iris_x = np.mean([lm[i].x for i in LEFT_IRIS])
    r_iris_x = np.mean([lm[i].x for i in RIGHT_IRIS])

    ear_weight = min(l_ear, r_ear) / 0.25
    ear_weight = float(np.clip(ear_weight, 0.3, 1.0))

    corner_mid = (l_corner + r_corner) / 2.0
    iris_mid   = (l_iris_x * ear_weight + corner_mid * (1 - ear_weight) +
                  r_iris_x * ear_weight + corner_mid * (1 - ear_weight)) / 2.0

    eye_width = r_corner - l_corner
    if eye_width < 1e-6:
        return 0.5, min(l_ear, r_ear)
    return (iris_mid - l_corner) / eye_width, min(l_ear, r_ear)


def get_iris_center(lm, indices, w, h):
    pts = [(lm[i].x * w, lm[i].y * h) for i in indices]
    return int(np.mean([p[0] for p in pts])), int(np.mean([p[1] for p in pts]))


def get_head_dx(lm):
    nose_x    = lm[1].x
    eye_mid_x = (lm[33].x + lm[263].x) / 2.0
    return abs(nose_x - eye_mid_x)


def get_head_pose(lm):
    nose_x      = lm[1].x
    eye_mid_x   = (lm[33].x + lm[263].x) / 2.0
    inter_eye   = abs(lm[263].x - lm[33].x)
    if inter_eye < 1e-6:
        return "CENTER"

    offset_x = (nose_x - eye_mid_x) / inter_eye

    forehead_y  = lm[10].y
    chin_y      = lm[199].y
    face_h      = chin_y - forehead_y
    if face_h < 1e-6:
        return "CENTER"
    nose_norm_y = (lm[1].y - forehead_y) / face_h

    if   offset_x >  0.12: return "RIGHT"
    elif offset_x < -0.12: return "LEFT"
    elif nose_norm_y > 0.60: return "DOWN"
    else: return "CENTER"


# ═══════════════════════════════════════════════════════════════════════
#  GAZE STATE MACHINE
# ═══════════════════════════════════════════════════════════════════════
class GazeStateMachine:
    FIXATION      = "FIXATION"
    LEFT_SACCADE  = "LEFT_SACCADE"
    RIGHT_SACCADE = "RIGHT_SACCADE"

    VEL_THRESH     = 0.003
    SUSTAIN_FRAMES = 3

    def __init__(self):
        self.state         = self.FIXATION
        self.sustain_left  = 0
        self.sustain_right = 0
        self.history       = deque(maxlen=15)

    def update(self, vel):
        if vel < -self.VEL_THRESH:
            self.sustain_left  += 1
            self.sustain_right  = 0
        elif vel > self.VEL_THRESH:
            self.sustain_right += 1
            self.sustain_left   = 0
        else:
            self.sustain_left  = max(0, self.sustain_left  - 1)
            self.sustain_right = max(0, self.sustain_right - 1)

        if self.sustain_left >= self.SUSTAIN_FRAMES:
            self.state = self.LEFT_SACCADE
        elif self.sustain_right >= self.SUSTAIN_FRAMES:
            self.state = self.RIGHT_SACCADE
        else:
            if self.sustain_left == 0 and self.sustain_right == 0:
                self.state = self.FIXATION

        self.history.append(self.state)
        return self.state

    def dominant(self):
        if not self.history:
            return self.FIXATION
        from collections import Counter
        return Counter(self.history).most_common(1)[0][0]


# ═══════════════════════════════════════════════════════════════════════
#  READING DETECTOR  (per-face instance)
# ═══════════════════════════════════════════════════════════════════════
class ReadingDetector:
    def __init__(self):
        self.kalman        = KalmanFilter1D(process_noise=5e-5, measurement_noise=8e-3)
        self.gaze_sm       = GazeStateMachine()

        self.smooth_buf    = deque(maxlen=5)
        self.prev_x        = None
        self.smooth_x      = None

        self.MIN_SWEEP     = 0.015
        self.MAX_SWEEP     = 0.060
        self.MIN_RETURN    = 0.008
        self.NOISE_FLOOR   = 0.003
        self.JUMP_REJECT   = 0.060

        
        self.SUSTAIN_FRAMES = 5
        self.sustain_count  = 0

     
        self.MIN_SWEEP_GAP  = 0.30
        self.last_sweep_at  = 0.0

       
        self.WINDOW_SEC    = 5
        self.THRESHOLD     = 3
        self.sweep_times   = deque()
        self.total_sweeps  = 0
        self.rejected      = 0
        self.last_flash    = 0.0

        self.sweep_anchor  = None
        self.peak_x        = None
        self.in_sweep      = False

        self.HEAD_MOTION_THRESH = 0.02

        self.JITTER_BUF        = deque(maxlen=15)
        self.JITTER_RESET_BAND = 0.005

       
        self.warmup_buf    = deque(maxlen=WARMUP_FRAMES)
        self.warmed_up     = False

    def _finish_warmup(self):
        
        seed = float(np.mean(self.warmup_buf))
        self.kalman.reset(seed)
        self.prev_x = self.smooth_x = seed
        self.sweep_anchor = self.peak_x = seed
        self.warmed_up = True

   
    def update(self, raw_x, head_dx=0.0, ear=1.0):
        now = time.time()


        if not self.warmed_up:
            self.warmup_buf.append(raw_x)
            if len(self.warmup_buf) >= WARMUP_FRAMES:
                self._finish_warmup()
            return

       
        if ear < EAR_BLINK_THRESH:
            self.rejected += 1
            return

        while self.sweep_times and self.sweep_times[0] < now - self.WINDOW_SEC:
            self.sweep_times.popleft()

        kalman_x = self.kalman.update(raw_x)
        vel      = self.kalman.velocity
        self.gaze_sm.update(vel)

        if self.prev_x is None:
            self.prev_x = self.smooth_x = kalman_x
            self.sweep_anchor = self.peak_x = kalman_x
            self.JITTER_BUF.append(kalman_x)
            return

        if head_dx > self.HEAD_MOTION_THRESH:
            self.sweep_anchor  = kalman_x
            self.peak_x        = kalman_x
            self.sustain_count = 0
            self.in_sweep      = False
            self.prev_x        = kalman_x
            self.smooth_buf.append(kalman_x)
            self.JITTER_BUF.append(kalman_x)
            return

        self.smooth_buf.append(kalman_x)
        x = kalman_x

        if abs(x - self.prev_x) > self.JUMP_REJECT:
            self.prev_x = x
            self.JITTER_BUF.append(x)
            return

        self.smooth_x = x
        self.prev_x   = x
        self.JITTER_BUF.append(x)

        if len(self.JITTER_BUF) >= 8:
            baseline = float(np.mean(self.JITTER_BUF))
            if self.sweep_anchor is not None and \
               self.sweep_anchor < baseline - self.JITTER_RESET_BAND:
                self.sweep_anchor  = x
                self.peak_x        = x
                self.sustain_count = 0
                self.in_sweep      = False

        if not self.in_sweep and self.sweep_anchor is not None:
            drift = abs(self.sweep_anchor - x)
            if drift > self.MAX_SWEEP * 1.2:
                self.sweep_anchor  = x
                self.peak_x        = x
                self.sustain_count = 0

        if not self.in_sweep:
      
            if x < self.peak_x and vel < VEL_LEFT_THRESH:
                self.peak_x = x
                rise = self.sweep_anchor - self.peak_x
                if self.MIN_SWEEP <= rise <= self.MAX_SWEEP:
                    self.sustain_count += 1
                    if self.sustain_count >= self.SUSTAIN_FRAMES:
                        self.in_sweep      = True
                        self.sustain_count = 0
                else:
                    self.sustain_count = 0
            elif x > self.sweep_anchor + self.NOISE_FLOOR:
                self.sweep_anchor  = self.peak_x = x
                self.sustain_count = 0
        else:
            if x < self.peak_x:
                self.peak_x = x
            span = self.sweep_anchor - self.peak_x
            drop = x - self.peak_x

            if span > self.MAX_SWEEP:
                self.rejected     += 1
                self.in_sweep      = False
                self.sweep_anchor  = self.peak_x = x
                self.sustain_count = 0
                return

            if drop >= self.MIN_RETURN:
                if now - self.last_sweep_at < self.MIN_SWEEP_GAP:
                    self.rejected += 1
                else:
                    self.sweep_times.append(now)
                    self.total_sweeps  += 1
                    self.last_flash     = now
                    self.last_sweep_at  = now

                self.in_sweep      = False
                self.sweep_anchor  = self.peak_x = x
                self.sustain_count = 0

    def sweeps_in_window(self):
        now = time.time()
        return sum(1 for t in self.sweep_times if t >= now - self.WINDOW_SEC)

    def is_reading(self):
        return self.warmed_up and self.sweeps_in_window() >= self.THRESHOLD


# ═══════════════════════════════════════════════════════════════════════
#  HEAD MOVEMENT TRACKER
# ═══════════════════════════════════════════════════════════════════════
def get_head_pose_from_lm(lm):
    return get_head_pose(lm)


class HeadMovementTracker:
    def __init__(self):
        self.current_dir   = "CENTER"
        self.dir_start     = None

        self.total_left_sec  = 0.0
        self.total_right_sec = 0.0

        self.events = []
        self.MIN_LOG_GAP = 1.0

    def update(self, head_pose: str):
        now = time.time()

        if head_pose != self.current_dir:
            if self.current_dir in ("LEFT", "RIGHT") and self.dir_start is not None:
                duration = now - self.dir_start
                if duration >= 0.2:
                    if self.current_dir == "LEFT":
                        self.total_left_sec += duration
                    else:
                        self.total_right_sec += duration

                    ts = datetime.now().strftime("%H:%M:%S")
                    self.events.append({
                        "time":      ts,
                        "direction": self.current_dir,
                        "duration":  round(duration, 2),
                    })

            self.current_dir = head_pose
            self.dir_start   = now if head_pose in ("LEFT", "RIGHT") else None

    def get_totals(self):
        now = time.time()
        extra_left = extra_right = 0.0
        if self.current_dir == "LEFT"  and self.dir_start:
            extra_left  = now - self.dir_start
        if self.current_dir == "RIGHT" and self.dir_start:
            extra_right = now - self.dir_start
        return (
            round(self.total_left_sec  + extra_left,  1),
            round(self.total_right_sec + extra_right, 1),
        )

    def finalize(self):
        self.update("CENTER")


# ═══════════════════════════════════════════════════════════════════════
#  SESSION LOGGER
# ═══════════════════════════════════════════════════════════════════════
class SessionLogger:
    def __init__(self):
        self.start          = time.time()
        self.reading_start  = None
        self.reading_secs   = 0.0
        self.reading_events = []
        self.snapshots      = []
        self.last_snap      = 0.0

    def elapsed_sec(self):  return time.time() - self.start

    def reading_sec(self):
        active = (time.time() - self.reading_start) if self.reading_start else 0
        return self.reading_secs + active

    def tick_reading(self, is_reading):
        if is_reading and self.reading_start is None:
            self.reading_start = time.time()
        elif not is_reading and self.reading_start is not None:
            dur = time.time() - self.reading_start
            self.reading_secs += dur
            self.reading_events.append((
                datetime.fromtimestamp(self.reading_start).strftime("%H:%M:%S"),
                datetime.now().strftime("%H:%M:%S"),
                round(dur, 1)
            ))
            self.reading_start = None

    def snapshot(self, is_reading, gaze_state, head_pose, norm_x):
        now = self.elapsed_sec()
        if now - self.last_snap >= 5.0:
            self.snapshots.append((
                round(now, 0),
                "YES" if is_reading else "NO",
                gaze_state,
                head_pose,
                round(norm_x, 3),
            ))
            self.last_snap = now

    def finalize(self):
        if self.reading_start:
            dur = time.time() - self.reading_start
            self.reading_secs += dur
            self.reading_events.append((
                datetime.fromtimestamp(self.reading_start).strftime("%H:%M:%S"),
                datetime.now().strftime("%H:%M:%S"),
                round(dur, 1)
            ))
            self.reading_start = None


# ═══════════════════════════════════════════════════════════════════════
#  PDF REPORT
# ═══════════════════════════════════════════════════════════════════════
def save_pdf(logger: SessionLogger, head_tracker: HeadMovementTracker,
             total_sweeps, rejected):
    logger.finalize()
    head_tracker.finalize()

    total_sec   = logger.elapsed_sec()
    reading_sec = logger.reading_sec()
    pct         = (reading_sec / max(total_sec, 0.01)) * 100
    reading_score = round((pct / 100) * 10, 1)
    left_sec, right_sec = head_tracker.get_totals()

    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Reading & Attention Session Report", ln=True, align="C")
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Session Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for label, val in [
        ("Date",             datetime.now().strftime("%Y-%m-%d  %H:%M")),
        ("Total session",    f"{total_sec:.1f} sec"),
        ("Reading time",     f"{reading_sec:.1f} sec  ({pct:.1f}%)"),
        ("Not reading",      f"{total_sec - reading_sec:.1f} sec"),
        ("Total sweeps",     str(total_sweeps)),
        ("Rejected (noise)", str(rejected)),
        ("Reading score",    f"{reading_score}/10"),
    ]:
        pdf.cell(70, 7, label, border=1)
        pdf.cell(110, 7, val,  border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Reading Periods", ln=True)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(220, 220, 220)
    for cw, label in zip([50, 50, 80], ["Start", "End", "Duration (sec)"]):
        pdf.cell(cw, 8, label, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    if logger.reading_events:
        for start, end, dur in logger.reading_events:
            pdf.cell(50, 7, start,     border=1)
            pdf.cell(50, 7, end,       border=1)
            pdf.cell(80, 7, f"{dur}s", border=1, ln=True)
    else:
        pdf.cell(0, 7, "No reading detected", border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Head Movement Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    for label, val in [
        ("Total time looking LEFT",   f"{left_sec:.1f} sec"),
        ("Total time looking RIGHT",  f"{right_sec:.1f} sec"),
        ("Total movement events",     str(len(head_tracker.events))),
    ]:
        pdf.cell(80, 7, label, border=1)
        pdf.cell(100, 7, val,  border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Head Movement Event Log", ln=True)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(220, 220, 220)
    for cw, label in zip([50, 60, 70], ["Time", "Direction", "Duration (sec)"]):
        pdf.cell(cw, 8, label, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    if head_tracker.events:
        for ev in head_tracker.events:
            pdf.cell(50, 7, ev["time"],            border=1)
            pdf.cell(60, 7, ev["direction"],       border=1)
            pdf.cell(70, 7, f"{ev['duration']}s",  border=1, ln=True)
            if pdf.get_y() > 265:
                pdf.add_page()
    else:
        pdf.cell(0, 7, "No head movement events recorded", border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Activity Log  (every 5 seconds)", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(220, 220, 220)
    for cw, label in zip([28, 25, 40, 40, 35], ["Time(s)", "Reading", "Gaze State", "Head", "Eye Ratio"]):
        pdf.cell(cw, 8, label, border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for elapsed, reading, gaze_state, head, norm_x in logger.snapshots:
        pdf.cell(28, 6, f"{elapsed:.0f}s",  border=1)
        pdf.cell(25, 6, reading,             border=1)
        pdf.cell(40, 6, gaze_state,          border=1)
        pdf.cell(40, 6, head,                border=1)
        pdf.cell(35, 6, str(norm_x),         border=1, ln=True)
        if pdf.get_y() > 265:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_fill_color(220, 220, 220)
            for cw, label in zip([28, 25, 40, 40, 35], ["Time(s)", "Reading", "Gaze State", "Head", "Eye Ratio"]):
                pdf.cell(cw, 8, label, border=1, fill=True)
            pdf.ln()
            pdf.set_font("Helvetica", "", 9)

    out_dir = Path.home() / "Desktop/go"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(str(out))

    print(f"\nPDF saved : {out}")
    print(f"Session   : {total_sec:.1f}s")
    print(f"Reading   : {reading_sec:.1f}s ({pct:.1f}%)")
    print(f"Head LEFT : {left_sec:.1f}s   HEAD RIGHT: {right_sec:.1f}s")
    print(f"Movements : {len(head_tracker.events)}")


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════
def main():
    cap          = cv2.VideoCapture(0)
    logger       = SessionLogger()
    head_tracker = HeadMovementTracker()

    face_detectors: dict[int, ReadingDetector] = {}

    face_detector = mp_face_detect.FaceDetection(
        model_selection=0, min_detection_confidence=0.5)

    norm_x     = 0.5
    head_pose  = "NO FACE"
    gaze_state = GazeStateMachine.FIXATION
    is_reading = False

    print("Running — press Q to quit and save PDF")
    print(f"Warming up for {WARMUP_FRAMES} frames (~1 second)…")

    with mp_face_mesh.FaceMesh(
        max_num_faces=6,
        refine_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as mesh:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            h, w  = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Fast face count
            fd_res  = face_detector.process(rgb)
            n_faces = len(fd_res.detections) if fd_res.detections else 0

            mesh_res = mesh.process(rgb)

            # Reset per-frame defaults
            head_pose  = "NO FACE"
            gaze_state = GazeStateMachine.FIXATION
            is_reading = False

            if mesh_res.multi_face_landmarks:
                active_indices = set(range(len(mesh_res.multi_face_landmarks)))

                # Remove stale detectors for faces that disappeared
                stale = [k for k in face_detectors if k not in active_indices]
                for k in stale:
                    del face_detectors[k]

                for i, face_lm in enumerate(mesh_res.multi_face_landmarks):
                    lm = face_lm.landmark

                    if i not in face_detectors:
                        face_detectors[i] = ReadingDetector()

                    det = face_detectors[i]

                    # FIX-D: get_stable_eye_ratio now also returns min EAR
                    raw_x, ear = get_stable_eye_ratio(lm)
                    head_dx    = get_head_dx(lm)

                    # Pass ear so blink frames are dropped inside update()
                    det.update(raw_x, head_dx, ear=ear)

                    # Draw iris dots
                    lx, ly = get_iris_center(lm, LEFT_IRIS,  w, h)
                    rx, ry = get_iris_center(lm, RIGHT_IRIS, w, h)
                    cv2.circle(frame, (lx, ly), 3, (0, 255, 255), -1)
                    cv2.circle(frame, (rx, ry), 3, (0, 255, 255), -1)

                    # Only use face 0 for logging, and only when exactly 1 face present
                    if i == 0:
                        norm_x     = raw_x
                        head_pose  = get_head_pose(lm)
                        gaze_state = det.gaze_sm.state

                        if n_faces == 1:
                            is_reading = det.is_reading()
                        else:
                            is_reading = False

            # Update trackers
            head_tracker.update(head_pose)

            # Only log reading time when exactly one face is present
            logger.tick_reading(is_reading and n_faces == 1)
            logger.snapshot(is_reading, gaze_state, head_pose, norm_x)

            left_sec, right_sec = head_tracker.get_totals()

            det0      = face_detectors.get(0)
            sweeps    = det0.sweeps_in_window()  if det0 else 0
            flash     = det0 and (time.time() - det0.last_flash) < 0.5
            threshold = det0.THRESHOLD           if det0 else 4
            warmed_up = det0.warmed_up           if det0 else False

            # ── UI ────────────────────────────────────────────────────
            cv2.rectangle(frame, (0, 0), (w, 145), (20, 20, 20), -1)

            # Warm-up overlay
            if not warmed_up:
                warmup_pct = len(det0.warmup_buf) / WARMUP_FRAMES if det0 else 0
                cv2.putText(frame, f"CALIBRATING… {int(warmup_pct*100)}%",
                            (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (200, 200, 50), 2)
            else:
                r_label = "READING" if is_reading else "NOT READING"
                if n_faces > 1:
                    r_label = f"MULTIPLE FACES ({n_faces}) — PAUSED"
                r_color = (50, 230, 100) if is_reading else (60, 80, 220)
                if n_faces > 1:
                    r_color = (30, 150, 200)
                cv2.putText(frame, r_label, (15, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, r_color, 2)

                cv2.rectangle(frame, (15, 46), (315, 58), (50, 50, 50), -1)
                filled = int((min(sweeps, threshold) / threshold) * 300)
                cv2.rectangle(frame, (15, 46), (15 + filled, 58), r_color, -1)

            # Gaze state
            gaze_color = (0, 220, 255) if gaze_state != GazeStateMachine.FIXATION else (150, 150, 150)
            cv2.putText(frame, f"GAZE: {gaze_state}", (w - 260, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, gaze_color, 2)

            cv2.putText(frame,
                        f"head:{head_pose}  faces:{n_faces}",
                        (15, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 160, 160), 1)

            cv2.putText(frame,
                        f"head LEFT:{left_sec:.1f}s  RIGHT:{right_sec:.1f}s",
                        (15, 96),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 200, 255), 1)

            total_sweeps_display = det0.total_sweeps if det0 else 0
            rejected_display     = det0.rejected     if det0 else 0
            cv2.putText(frame,
                        f"session:{logger.elapsed_sec():.0f}s  "
                        f"reading:{logger.reading_sec():.0f}s  "
                        f"sweeps:{total_sweeps_display}  "
                        f"rejected:{rejected_display}",
                        (15, 116),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

            if head_tracker.events:
                last_ev = head_tracker.events[-1]
                cv2.putText(frame,
                            f"last move: {last_ev['direction']} @ {last_ev['time']} ({last_ev['duration']}s)",
                            (15, 133),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 180, 80), 1)

            if flash:
                cv2.putText(frame, "SWEEP!", (w // 2 - 55, h - 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 255), 2)

            if head_pose in ("LEFT", "RIGHT"):
                banner_color = (30, 30, 180) if head_pose == "LEFT" else (180, 30, 30)
                cv2.rectangle(frame, (0, 143), (w, 163), banner_color, -1)
                cv2.putText(frame, f"  HEAD TURNED {head_pose}", (10, 158),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            # Position bar
            bx1, bx2, by = 15, w - 15, h - 12
            cv2.rectangle(frame, (bx1, by - 5), (bx2, by + 5), (40, 40, 40), -1)
            def to_bar(v):
                return int(bx1 + (v - 0.46) / 0.08 * (bx2 - bx1))
            if det0 and det0.sweep_anchor is not None:
                ax = max(bx1, min(bx2, to_bar(det0.sweep_anchor)))
                cv2.line(frame, (ax, by - 8), (ax, by + 8), (100, 100, 255), 2)
            if det0 and det0.peak_x is not None:
                px2 = max(bx1, min(bx2, to_bar(det0.peak_x)))
                cv2.line(frame, (px2, by - 8), (px2, by + 8), (255, 180, 0), 2)
            dot = max(bx1, min(bx2, to_bar(norm_x)))
            cv2.circle(frame, (dot, by), 6, (0, 255, 255), -1)

            anchor_str = f"{det0.sweep_anchor:.3f}" if det0 and det0.sweep_anchor else "---"
            peak_str   = f"{det0.peak_x:.3f}"       if det0 and det0.peak_x       else "---"
            vel_str    = f"{det0.kalman.velocity:.4f}" if det0 else "---"
            cv2.putText(frame,
                        f"raw:{norm_x:.3f} anchor:{anchor_str} peak:{peak_str} vel:{vel_str}",
                        (15, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)

            cv2.imshow("Reading + Attention Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    face_detector.close()

    det0 = face_detectors.get(0)
    save_pdf(logger, head_tracker,
             det0.total_sweeps if det0 else 0,
             det0.rejected     if det0 else 0)


if __name__ == "__main__":
    main()