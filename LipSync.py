import cv2
import numpy as np
import torch
import torch.nn.functional as F
import sounddevice as sd
import mediapipe as mp
from collections import deque
import threading
import queue
import time
from datetime import datetime
import torchaudio

TARGET_FPS   = 30.0
AUDIO_SR     = 16000
CHUNK_SEC    = 0.032

VAD_THRESH       = 0.55
VAD_ON_FRAC      = 0.60
VAD_SMOOTH_SEC   = 0.5
VAD_RISE         = 0.6
VAD_FALL         = 0.05
VAD_COMMIT_LEVEL = 0.35

LIP_THRESH       = 0.06
LIP_ON_FRAC      = 0.45
LIP_SMOOTH_SEC   = 0.5
LIP_STRONG_FRAC  = 0.4

KALMAN_Q = 0.01
KALMAN_R = 0.1

MAX_LANDMARK_AGE        = 0.5
FACE_PERSISTENCE_FRAMES = max(1, int(MAX_LANDMARK_AGE * TARGET_FPS))

SYNC_WIN_SEC     = 2.5
LIP_LEAD_SEC     = 0.50

MIN_VOICE_FRAMES   = 20
MIN_OVERLAP_FRAMES = 10
MIN_PENDING_TIME   = 0.7

EMA_ALPHA           = 0.15
SYNC_THRESHOLD      = 0.60
OFFSCREEN_THRESHOLD = 0.30

EMA_FLOOR           = 0.2
EMA_IDLE_DECAY      = 0.98
AUDIO_ONLY_EMA_MAX  = 0.8

OFFSCREEN_CONFIRM_SEC = 0.9
OFFSCREEN_EXIT_SEC    = 0.6

MIN_SYNC_FRAMES     = 12
REAL_SYNC_RATIO     = 0.40

VOICE_ON_HOLD    = 0.35
LIP_ON_HOLD      = 0.25

MIN_DWELL = {
    "SPEAKING":        0.8,
    "OFFSCREEN_AUDIO": 1.0,
    "SILENT":          0.3,
    "SYNC_PENDING":    MIN_PENDING_TIME,
    "INITIALIZING":    0.0,
}

WARMUP_SEC       = 3.0
DISPLAY_WIDTH    = 640
debug_mode       = True

SPEAKER_SIM_THRESHOLD     = 0.55
SPEAKER_ENROLL_SEC        = 4.0
SPEAKER_EMBED_INTERVAL    = 0.5
SPEAKER_EMBED_MIN_SEC     = 0.8
SPEAKER_CONF_RISE         = 0.4
SPEAKER_CONF_FALL         = 0.15
SPEAKER_COMMIT_LEVEL      = 0.55
SPEAKER_CONF_FLOOR        = 0.15
SPEAKER_ENROLL_CLIPS      = 2
ENROLL_COOLDOWN_SEC       = 2.0

EMBED_MIN_RMS             = 0.005
EMBED_MIN_VAD_PROB        = 0.60
EMBED_MIN_SEC             = 0.8

SPEAKER_MISMATCH_FRAMES_THRESHOLD = 45
SPEAKER_ADAPTIVE_MARGIN   = 0.05
SPEAKER_SIM_HISTORY_LEN   = 20

AV_MAX_DRIFT_SEC          = 0.12

UPPER_INNER = [13, 312, 311, 310, 82, 81, 80]
LOWER_INNER = [14, 317, 318, 319, 87, 88, 89]
CORNERS     = [61, 291]
FACE_L      = 234
FACE_R      = 454

lock    = threading.Lock()
running = threading.Event()
running.set()

vad_raw   = deque(maxlen=5000)
lip_raw   = deque(maxlen=5000)
event_buf = deque(maxlen=5000)

audio_pcm_buf = deque(maxlen=int(AUDIO_SR * 10))
audio_ts_buf  = deque(maxlen=int(AUDIO_SR * 10))

embedding_request_q  = queue.Queue(maxsize=4)
embedding_result_q   = queue.Queue(maxsize=8)

prev_lip_ratio    = 0.0
prev_state        = "INITIALIZING"
state_entered_at  = 0.0
state_changes     = deque(maxlen=5)

sync_pending_since    = None
_ema_overlap          = 0.5
_ema_initialized      = False
_offscreen_low_since  = None
_offscreen_exit_since = None
_sync_confirm_counter = 0
_vad_confidence       = 0.0

_face_buffer      = deque(maxlen=FACE_PERSISTENCE_FRAMES)
_last_landmarks   = None
_last_landmark_ts = 0.0
_last_video_ts    = 0.0

_speaker_encoder        = None
_my_embedding           = None
_live_embedding         = None
_speaker_similarity     = 0.0
_speaker_confidence     = 0.5
_speaker_match          = False
_enroll_pcm             = []
_enrolling              = False
_enroll_start           = None
_last_embed_time        = 0.0
_speaker_status_msg     = "Press E to enroll your voice"
_awaiting_enrollment_result = False
_enroll_embeddings      = []
_enroll_cooldown_until  = 0.0
_speaker_mismatch_frames = 0
_sim_history = deque(maxlen=SPEAKER_SIM_HISTORY_LEN)
_offscreen_confirm_since = None

_session_start      = time.time()
_state_durations    = {"SPEAKING": 0.0, "SILENT": 0.0,
                       "OFFSCREEN_AUDIO": 0.0, "SYNC_PENDING": 0.0,
                       "INITIALIZING": 0.0}
_last_state_time    = time.time()
_rating_history     = deque(maxlen=300)
_pdf_saved          = False

_offscreen_episodes = []
_current_offscreen_start = None


class LipKalman:
    def __init__(self):
        self.x = 0.0
        self.p = 1.0

    def update(self, z):
        self.p += KALMAN_Q
        k = self.p / (self.p + KALMAN_R)
        self.x += k * (z - self.x)
        self.p *= (1 - k)
        return self.x

    def reset(self):
        self.x = 0.0
        self.p = 1.0

lip_kalman       = LipKalman()
_prev_kalman_val = 0.0


def load_speaker_encoder():
    global _speaker_encoder
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        print("[SPEAKER] Loading ECAPA-TDNN …")
        _speaker_encoder = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
        )
        print("[SPEAKER] ECAPA-TDNN loaded ✓")
    except Exception as e:
        print(f"[SPEAKER] WARNING: {e}")
        print("[SPEAKER] Speaker verification disabled.")
        _speaker_encoder = None


def compute_embedding(pcm_samples: list):
    if _speaker_encoder is None:
        return None
    if len(pcm_samples) < int(SPEAKER_EMBED_MIN_SEC * AUDIO_SR):
        return None
    try:
        sig = torch.tensor(pcm_samples, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return _speaker_encoder.encode_batch(sig)
    except Exception as e:
        print(f"[SPEAKER] Embedding error: {e}")
        return None


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.squeeze().unsqueeze(0),
                               b.squeeze().unsqueeze(0)).item()


def adaptive_sim_threshold() -> float:
    with lock:
        history_snapshot = list(_sim_history)
    if len(history_snapshot) < 5:
        return SPEAKER_SIM_THRESHOLD
    mean = float(np.mean(history_snapshot))
    return max(SPEAKER_SIM_THRESHOLD - SPEAKER_ADAPTIVE_MARGIN,
               mean - SPEAKER_ADAPTIVE_MARGIN)


def audio_is_clean(pcm_samples: list, vad_prob: float) -> bool:
    if vad_prob < EMBED_MIN_VAD_PROB:
        return False
    if len(pcm_samples) < int(EMBED_MIN_SEC * AUDIO_SR):
        return False
    rms = float(np.sqrt(np.mean(np.square(pcm_samples))))
    if rms < EMBED_MIN_RMS:
        return False
    return True


def embedding_worker():
    while running.is_set():
        try:
            pcm = embedding_request_q.get(timeout=0.2)
        except queue.Empty:
            continue
        emb = compute_embedding(pcm)
        if emb is not None:
            try:
                embedding_result_q.put(emb, timeout=0.5)
            except queue.Full:
                print("[EMBED WORKER] result queue full — dropping result")


def audio_worker():
    global _enroll_pcm, _enrolling, _enroll_start
    global _my_embedding, _live_embedding, _speaker_similarity
    global _speaker_match, _speaker_status_msg, _last_embed_time
    global _speaker_confidence, _awaiting_enrollment_result, _enroll_embeddings
    global _enroll_cooldown_until

    print("[AUDIO] Loading Silero VAD …")
    model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )
    print("[AUDIO] VAD loaded.")

    chunk_samples = int(CHUNK_SEC * AUDIO_SR)
    stream = sd.InputStream(samplerate=AUDIO_SR, channels=1, dtype="float32")
    stream.start()

    recent_vad_probs = deque(maxlen=20)

    try:
        while running.is_set():
            chunk, _ = stream.read(chunk_samples)
            t       = time.time()
            samples = chunk[:, 0].tolist()

            tensor = torch.tensor(chunk[:, 0]).unsqueeze(0)
            prob   = model(tensor, AUDIO_SR).item()
            recent_vad_probs.append(prob)

            with lock:
                vad_raw.append((t, prob))
                audio_pcm_buf.extend(samples)
                n = len(samples)
                audio_ts_buf.extend(
                    t + i / AUDIO_SR for i in range(n)
                )

            with lock:
                is_enrolling  = _enrolling
                enroll_start  = _enroll_start

            if is_enrolling:
                if prob > 0.25:
                    _enroll_pcm.extend(samples)
                elapsed = t - (enroll_start or t)
                if elapsed >= SPEAKER_ENROLL_SEC:
                    pcm_copy = list(_enroll_pcm)
                    try:
                        embedding_request_q.put_nowait(pcm_copy)
                    except queue.Full:
                        pass
                    with lock:
                        _enrolling  = False
                        _enroll_pcm = []
                        _speaker_status_msg = "Enrolling… (processing)"
                    print("[SPEAKER] Enrollment audio sent to embedding thread")

            try:
                emb = embedding_result_q.get_nowait()

                with lock:
                    is_enroll_result = _awaiting_enrollment_result
                    if is_enroll_result:
                        _enroll_embeddings.append(emb)
                        clips_so_far     = len(_enroll_embeddings)
                        embeds_copy      = list(_enroll_embeddings) if clips_so_far >= SPEAKER_ENROLL_CLIPS else None
                    else:
                        ref_copy = _my_embedding
                        cur_vad  = vad_raw[-1][1] if vad_raw else 0.0

                if is_enroll_result:
                    if embeds_copy is not None:
                        stacked    = torch.stack([e.squeeze() for e in embeds_copy], dim=0)
                        new_ref    = torch.mean(stacked, dim=0).unsqueeze(0).unsqueeze(0)
                        drained = 0
                        while True:
                            try:
                                embedding_result_q.get_nowait()
                                drained += 1
                            except queue.Empty:
                                break
                        with lock:
                            _my_embedding               = new_ref
                            _enroll_embeddings.clear()
                            _awaiting_enrollment_result = False
                            _enroll_cooldown_until      = time.time() + ENROLL_COOLDOWN_SEC
                            _speaker_status_msg = (
                                f"✓ Voice enrolled (averaged {SPEAKER_ENROLL_CLIPS} clips)"
                            )
                        print(f"[SPEAKER] Reference embedding averaged from "
                              f"{SPEAKER_ENROLL_CLIPS} clips: {new_ref.shape}")
                        if drained:
                            print(f"[SPEAKER] Drained {drained} stale result(s) after enrollment")
                    else:
                        remaining = SPEAKER_ENROLL_CLIPS - clips_so_far
                        with lock:
                            _awaiting_enrollment_result = False
                            _speaker_status_msg = (
                                f"Clip {clips_so_far}/{SPEAKER_ENROLL_CLIPS} done — "
                                f"press E {remaining}x more to finish enrollment"
                            )
                        print(f"[SPEAKER] Enrollment clip {clips_so_far}/"
                              f"{SPEAKER_ENROLL_CLIPS} stored — press E for next clip")
                else:
                    if ref_copy is not None:
                        sim       = cosine_sim(ref_copy, emb)
                        thresh    = adaptive_sim_threshold()
                        raw_match = sim >= thresh
                        with lock:
                            if cur_vad > 0.5:
                                rate = SPEAKER_CONF_RISE if raw_match else SPEAKER_CONF_FALL
                                _speaker_confidence += rate * (
                                    (1.0 if raw_match else 0.0) - _speaker_confidence
                                )
                                _speaker_confidence = max(_speaker_confidence, SPEAKER_CONF_FLOOR)
                            _live_embedding     = emb
                            _speaker_similarity = sim
                            _speaker_match      = _speaker_confidence >= SPEAKER_COMMIT_LEVEL
                            _sim_history.append(sim)
                        print(f"[SPK DEBUG] sim={sim:.3f} conf={_speaker_confidence:.2f} "
                              f"thresh={thresh:.3f} vad={cur_vad:.2f} "
                              f"match={'Y' if _speaker_match else 'N'}")
            except queue.Empty:
                pass

            with lock:
                enrolled          = _my_embedding is not None
                enrolling_now     = _enrolling
                enough_time_since = (t - _last_embed_time) >= SPEAKER_EMBED_INTERVAL
                awaiting_enroll   = _awaiting_enrollment_result
                in_cooldown       = t < _enroll_cooldown_until

            avg_vad = float(np.mean(recent_vad_probs)) if recent_vad_probs else 0.0

            if (
                enrolled
                and not enrolling_now
                and not awaiting_enroll
                and not in_cooldown
                and enough_time_since
                and prob > VAD_THRESH
            ):
                with lock:
                    recent_pcm = list(audio_pcm_buf)[-int(AUDIO_SR * 2):]

                if audio_is_clean(recent_pcm, avg_vad):
                    with lock:
                        _last_embed_time = t
                    try:
                        embedding_request_q.put_nowait(recent_pcm)
                    except queue.Full:
                        pass

    except Exception as e:
        print(f"[AUDIO] ERROR: {e}")
        import traceback; traceback.print_exc()
    finally:
        stream.stop()
        stream.close()


def update_vad_confidence(raw_vad_active: bool) -> float:
    global _vad_confidence
    target = 1.0 if raw_vad_active else 0.0
    rate   = VAD_RISE if raw_vad_active else VAD_FALL
    _vad_confidence += rate * (target - _vad_confidence)
    return _vad_confidence


def update_face_persistence(current_landmarks, now: float):
    global _last_landmarks, _last_landmark_ts, _last_video_ts

    detected = current_landmarks is not None
    _face_buffer.append(detected)
    _last_video_ts = now

    if detected:
        _last_landmarks   = current_landmarks
        _last_landmark_ts = now

    stable_present = any(_face_buffer)

    landmark_age = now - _last_landmark_ts
    if detected:
        landmarks_to_use = current_landmarks
    elif landmark_age <= MAX_LANDMARK_AGE:
        landmarks_to_use = _last_landmarks
    else:
        landmarks_to_use = None

    return stable_present, landmarks_to_use


def extract_lip_score(lm, w, h):
    global _prev_kalman_val

    pts = np.array([[lm[i].x * w, lm[i].y * h] for i in range(478)])

    face_width = np.linalg.norm(pts[FACE_L] - pts[FACE_R]) + 1e-6
    upper_pts  = np.mean([pts[i] for i in UPPER_INNER], axis=0)
    lower_pts  = np.mean([pts[i] for i in LOWER_INNER], axis=0)
    lip_open   = np.linalg.norm(upper_pts - lower_pts)
    raw_ratio  = lip_open / face_width
    filtered   = lip_kalman.update(raw_ratio)

    lip_width  = np.linalg.norm(pts[CORNERS[0]] - pts[CORNERS[1]]) + 1e-6
    mar        = lip_open / lip_width

    delta = abs(filtered - _prev_kalman_val)
    _prev_kalman_val = filtered

    score = 0.6 * filtered + 0.3 * mar + 0.1 * delta
    return score, filtered, raw_ratio, delta, mar


def smooth_bool(buf, thresh, frac, win, now):
    cutoff  = now - win
    entries = [v for t, v in buf if t >= cutoff]
    if not entries:
        return False, 0.0
    f = sum(1 for v in entries if v > thresh) / len(entries)
    return f >= frac, f


def hysteresis(raw_on, state_holder, on_since, off_since, on_hold, off_hold, now):
    cur = state_holder[0]
    if raw_on:
        off_since[0] = None
        if not cur:
            if on_since[0] is None:
                on_since[0] = now
            elif now - on_since[0] >= on_hold:
                state_holder[0] = True
                on_since[0]     = None
    else:
        on_since[0] = None
        if cur:
            if off_since[0] is None:
                off_since[0] = now
            elif now - off_since[0] >= off_hold:
                state_holder[0] = False
                off_since[0]    = None
    return state_holder[0]


def dwell_ok(candidate, now):
    dwell = now - state_entered_at
    min_d = MIN_DWELL.get(prev_state, 0.0)
    return dwell >= min_d


def temporal_overlap(now):
    global _ema_overlap, _ema_initialized

    cutoff = now - SYNC_WIN_SEC
    with lock:
        events = [(t, v, l) for t, v, l in event_buf if t >= cutoff]

    if not events:
        _ema_overlap = max(EMA_FLOOR, _ema_overlap * EMA_IDLE_DECAY)
        return _ema_overlap, 0, 0

    voice_frames = [(t, l) for t, v, l in events if v]

    if not voice_frames:
        _ema_overlap = max(EMA_FLOOR, _ema_overlap * (1 - EMA_ALPHA * 0.3))
        return _ema_overlap, 0, 0

    lip_times = sorted(t for t, v, l in events if l)

    both = 0
    for t_v, l_at_voice in voice_frames:
        if l_at_voice:
            both += 1
        else:
            lo = t_v - LIP_LEAD_SEC
            for t_l in lip_times:
                if lo <= t_l <= t_v:
                    both += 1
                    break

    raw_ratio = min(both / len(voice_frames), 1.0)

    if not _ema_initialized:
        _ema_overlap     = raw_ratio
        _ema_initialized = True
    else:
        _ema_overlap = EMA_ALPHA * raw_ratio + (1.0 - EMA_ALPHA) * _ema_overlap

    _ema_overlap = max(EMA_FLOOR, _ema_overlap)
    return _ema_overlap, both, len(voice_frames)


def av_timestamps_aligned(now: float) -> bool:
    with lock:
        if not audio_ts_buf:
            return True
        last_audio_ts = audio_ts_buf[-1]
    drift = abs(now - last_audio_ts)
    return drift <= AV_MAX_DRIFT_SEC


def _enter_offscreen_if_sustained(reason_tag: str, now: float,
                                  enough_evidence: bool) -> str:
    global _offscreen_confirm_since
    if not enough_evidence:
        return _make_pending(now)
    if _offscreen_confirm_since is None:
        _offscreen_confirm_since = now
        return _make_pending(now)
    elif now - _offscreen_confirm_since >= OFFSCREEN_CONFIRM_SEC:
        print(f"[OFFSCREEN] Entered via {reason_tag}")
        return "OFFSCREEN_AUDIO"
    return _make_pending(now)


def _make_pending(now: float) -> str:
    global sync_pending_since
    if sync_pending_since is None:
        sync_pending_since = now
    return "SYNC_PENDING"


# ── Score 1–10 with letter grade (for PDF) ───────────────────────────────────
def _score_to_grade(score: float):
    """Return (letter, description) for a 1.0–10.0 score."""
    if score >= 9.0:
        return "A", "Excellent — fully present"
    elif score >= 7.0:
        return "B", "Good — briefly offscreen"
    elif score >= 4.0:
        return "C", "Fair — noticeable offscreen periods"
    elif score >= 1.0:
        return "D", "Poor — frequently offscreen"
    else:
        return "F", "Critical — majority offscreen"


def compute_session_rating(state_durations: dict, total_sec: float,
                            speaker_enrolled: bool, spk_conf: float,
                            ema_overlap: float) -> float:
    """Returns a float 1.0–10.0."""
    if total_sec < 1.0:
        return 5.0

    speaking_sec  = state_durations.get("SPEAKING", 0.0)
    offscreen_sec = state_durations.get("OFFSCREEN_AUDIO", 0.0)
    silent_sec    = state_durations.get("SILENT", 0.0)

    active_sec = max(total_sec - silent_sec, 1e-6)

    speaking_ratio  = speaking_sec  / active_sec
    offscreen_ratio = offscreen_sec / active_sec

    av_score = speaking_ratio * 10.0 - offscreen_ratio * 6.0
    av_score = max(0.0, min(10.0, av_score))

    sync_score = ema_overlap * 10.0

    spk_score = 5.0
    if speaker_enrolled:
        spk_score = spk_conf * 10.0

    weights = (0.50, 0.30, 0.20) if speaker_enrolled else (0.65, 0.35, 0.0)
    raw = weights[0] * av_score + weights[1] * sync_score + weights[2] * spk_score
    return round(max(1.0, min(10.0, raw)), 1)


def _offscreen_pct_from_score(score: float) -> str:
    """Approximate offscreen % range from 1–10 score for display in rating scale."""
    if score >= 9.0:
        return "< 5%"
    elif score >= 7.0:
        return "5–15%"
    elif score >= 4.0:
        return "15–30%"
    elif score >= 1.0:
        return "30–50%"
    else:
        return "> 50%"


# ── PDF report: score shown as X/10 ──────────────────────────────────────────
def generate_pdf_report(filepath: str,
                         session_start: float,
                         state_durations: dict,
                         state_log: list,
                         rating: float,
                         speaker_enrolled: bool,
                         spk_conf: float,
                         spk_sim: float,
                         ema_overlap: float,
                         offscreen_episodes: list = None):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    except ImportError:
        print("[PDF] reportlab not installed — skipping PDF. pip install reportlab")
        return

    if offscreen_episodes is None:
        offscreen_episodes = []

    session_end  = time.time()
    total_sec    = max(session_end - session_start, 1.0)
    duration_str = f"{int(total_sec // 60)}m {int(total_sec % 60):02d}s"
    date_str     = datetime.fromtimestamp(session_start).strftime("%Y-%m-%d %H:%M:%S")
    gen_str      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Use the 1–10 rating directly
    score_display = rating          # e.g. 4.7
    grade, grade_desc = _score_to_grade(rating)

    offscreen_sec = state_durations.get("OFFSCREEN_AUDIO", 0.0)
    offscreen_pct = offscreen_sec / total_sec * 100.0
    offscreen_min = offscreen_sec / 60.0

    def _pct(sec):
        return f"{100 * sec / total_sec:.1f}%"

    def _fmt_dur(sec):
        m = int(sec // 60)
        s = int(sec % 60)
        return f"{m}m {s:02d}s"

    # Colours
    C_HEADER   = colors.HexColor("#1a1a2e")
    C_SUBHEAD  = colors.HexColor("#16213e")
    C_ACCENT   = colors.HexColor("#0f3460")
    C_MUTED    = colors.HexColor("#555555")
    C_LIGHT_BG = colors.HexColor("#f5f5f8")
    C_BORDER   = colors.HexColor("#dddddd")
    C_WHITE    = colors.white

    grade_color = (
        colors.HexColor("#27ae60") if grade == "A" else
        colors.HexColor("#2ecc71") if grade == "B" else
        colors.HexColor("#f39c12") if grade == "C" else
        colors.HexColor("#e67e22") if grade == "D" else
        colors.HexColor("#e74c3c")
    )

    doc = SimpleDocTemplate(
        filepath, pagesize=A4,
        topMargin=1.8*cm, bottomMargin=1.8*cm,
        leftMargin=2.0*cm, rightMargin=2.0*cm
    )
    styles = getSampleStyleSheet()

    S = lambda name, **kw: ParagraphStyle(name, parent=styles["Normal"], **kw)

    title_s  = S("T",  fontSize=22, textColor=C_HEADER,  alignment=TA_CENTER,
                 spaceAfter=14, fontName="Helvetica-Bold")
    sub_s    = S("Su", fontSize=10, textColor=C_MUTED,   alignment=TA_CENTER,
                 spaceAfter=16)
    head_s   = S("H",  fontSize=13, textColor=C_SUBHEAD, spaceBefore=14,
                 spaceAfter=6, fontName="Helvetica-Bold")
    body_s   = S("B",  fontSize=10, leading=15)
    cell_s   = S("C",  fontSize=10, leading=13)
    cell_c   = S("CC", fontSize=10, leading=13, alignment=TA_CENTER)
    hdr_s    = S("HC", fontSize=10, textColor=C_WHITE, alignment=TA_CENTER,
                 fontName="Helvetica-Bold")
    footer_s = S("F",  fontSize=8,  textColor=colors.HexColor("#aaaaaa"),
                 alignment=TA_CENTER)

    story = []

    # ── Title ────────────────────────────────────────────────────────────────
    story.append(Paragraph("AV Sync — Session Report", title_s))
    story.append(Paragraph(
        f"Session started: {date_str} | Duration: {duration_str}", sub_s))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=C_BORDER, spaceAfter=14))

    # ── Presence Rating card (score X/10) ────────────────────────────────────
    story.append(Paragraph("Presence Rating", head_s))

    score_table = Table(
        [[Paragraph(f"<b>{score_display}/10</b>", S("SC",
            fontSize=36, textColor=C_WHITE, alignment=TA_CENTER,
            fontName="Helvetica-Bold")),
          Table([
              [Paragraph(f"<b>Grade: {grade}</b>", S("GL",
                  fontSize=18, textColor=C_WHITE, fontName="Helvetica-Bold"))],
              [Paragraph(grade_desc, S("GD",
                  fontSize=11, textColor=C_WHITE))],
              [Paragraph(
                  f"Offscreen time: {offscreen_pct:.1f}% of session "
                  f"({offscreen_min:.2f} min)",
                  S("GO", fontSize=10, textColor=colors.HexColor("#eeeeee")))],
          ], colWidths=["100%"])
        ]],
        colWidths=["30%", "70%"]
    )
    score_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), grade_color),
        ("TOPPADDING",    (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
        ("LEFTPADDING",   (0, 0), (-1, -1), 14),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 14),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 16))

    # ── State Summary ────────────────────────────────────────────────────────
    story.append(Paragraph("State Summary", head_s))
    state_order = ["SPEAKING", "SILENT", "OFFSCREEN_AUDIO", "SYNC_PENDING", "INITIALIZING"]
    state_display = {
        "SPEAKING":        "SPEAKING",
        "SILENT":          "SILENT",
        "OFFSCREEN_AUDIO": "OFFSCREEN AUDIO",
        "SYNC_PENDING":    "SYNC PENDING",
        "INITIALIZING":    "INITIALIZING",
    }
    state_rows = [
        [Paragraph("<b>State</b>", hdr_s),
         Paragraph("<b>Total Time</b>", hdr_s),
         Paragraph("<b>Percentage</b>", hdr_s)]
    ]
    state_color_map = {
        "SPEAKING":        colors.HexColor("#27ae60"),
        "SILENT":          colors.HexColor("#7f8c8d"),
        "OFFSCREEN_AUDIO": colors.HexColor("#e74c3c"),
        "SYNC_PENDING":    colors.HexColor("#2980b9"),
        "INITIALIZING":    colors.HexColor("#95a5a6"),
    }
    for sname in state_order:
        dur = state_durations.get(sname, 0.0)
        if dur < 0.1:
            continue
        state_rows.append([
            Paragraph(state_display.get(sname, sname), cell_s),
            Paragraph(_fmt_dur(dur), cell_c),
            Paragraph(_pct(dur), cell_c),
        ])

    st = Table(state_rows, colWidths=["50%", "25%", "25%"])
    st_style = [
        ("BACKGROUND",    (0, 0), (-1, 0),  C_HEADER),
        ("FONTSIZE",      (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("GRID",          (0, 0), (-1, -1), 0.5, C_BORDER),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
         [C_WHITE, C_LIGHT_BG]),
    ]
    for i, sname in enumerate([s for s in state_order
                                if state_durations.get(s, 0.0) >= 0.1], 1):
        c = state_color_map.get(sname, colors.HexColor("#aaaaaa"))
        st_style += [
            ("BACKGROUND", (0, i), (0, i), c),
            ("TEXTCOLOR",  (0, i), (0, i), C_WHITE),
            ("FONTNAME",   (0, i), (0, i), "Helvetica-Bold"),
        ]
    st.setStyle(TableStyle(st_style))
    story.append(st)
    story.append(Spacer(1, 14))

    # ── Offscreen Episodes ───────────────────────────────────────────────────
    story.append(Paragraph("Offscreen Episodes", head_s))
    if offscreen_episodes:
        ep_rows = [
            [Paragraph("<b>#</b>", hdr_s),
             Paragraph("<b>Started At</b>", hdr_s),
             Paragraph("<b>Duration (min)</b>", hdr_s),
             Paragraph("<b>Duration (sec)</b>", hdr_s)]
        ]
        for idx, (ep_start, ep_dur) in enumerate(offscreen_episodes, 1):
            ep_rows.append([
                Paragraph(str(idx), cell_c),
                Paragraph(datetime.fromtimestamp(ep_start).strftime("%H:%M:%S"), cell_c),
                Paragraph(f"{ep_dur/60:.2f}", cell_c),
                Paragraph(f"{ep_dur:.1f}s", cell_c),
            ])
        total_ep_dur = sum(d for _, d in offscreen_episodes)
        ep_rows.append([
            Paragraph("<b>Total</b>", S("TB", fontSize=10,
                fontName="Helvetica-Bold", alignment=TA_CENTER)),
            Paragraph("", cell_c),
            Paragraph(f"<b>{total_ep_dur/60:.2f} min</b>",
                S("TB2", fontSize=10, fontName="Helvetica-Bold", alignment=TA_CENTER)),
            Paragraph(f"<b>across {len(offscreen_episodes)} episode(s)</b>",
                S("TB3", fontSize=10, fontName="Helvetica-Bold", alignment=TA_CENTER)),
        ])
        ep_t = Table(ep_rows, colWidths=["10%", "30%", "30%", "30%"])
        ep_t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  C_HEADER),
            ("BACKGROUND",    (0, -1),(-1, -1), C_LIGHT_BG),
            ("FONTSIZE",      (0, 0), (-1, -1), 10),
            ("TOPPADDING",    (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LEFTPADDING",   (0, 0), (-1, -1), 10),
            ("GRID",          (0, 0), (-1, -1), 0.5, C_BORDER),
            ("ROWBACKGROUNDS",(0, 1), (-1, -2),
             [C_WHITE, C_LIGHT_BG]),
        ]))
        story.append(ep_t)
    else:
        story.append(Paragraph("No offscreen episodes recorded.", body_s))
    story.append(Spacer(1, 14))

    # ── Rating Scale (1–10) ───────────────────────────────────────────────────
    story.append(Paragraph("Rating Scale", head_s))
    scale_rows = [
        [Paragraph("<b>Grade</b>", hdr_s),
         Paragraph("<b>Score</b>",       hdr_s),
         Paragraph("<b>Offscreen %</b>", hdr_s),
         Paragraph("<b>Description</b>", hdr_s)]
    ]
    scale_data = [
        ("A", "9–10", "< 5%",   "Excellent — fully present",          "#27ae60"),
        ("B", "7–9",  "5–15%",  "Good — briefly offscreen",           "#2ecc71"),
        ("C", "4–7",  "15–30%", "Fair — noticeable offscreen periods", "#f39c12"),
        ("D", "1–4",  "30–50%", "Poor — frequently offscreen",        "#e67e22"),
        ("F", "1",    "> 50%",  "Critical — majority offscreen",      "#e74c3c"),
    ]
    for g, sc, pct, desc, hex_c in scale_data:
        is_current = (g == grade)
        row_bg = colors.HexColor(hex_c) if is_current else C_WHITE
        txt_c  = C_WHITE if is_current else colors.HexColor("#333333")
        scale_rows.append([
            Paragraph(f"<b>{g}</b>", S(f"G{g}", fontSize=10,
                textColor=txt_c, alignment=TA_CENTER,
                fontName="Helvetica-Bold")),
            Paragraph(sc,   S(f"S{g}", fontSize=10, textColor=txt_c, alignment=TA_CENTER)),
            Paragraph(pct,  S(f"P{g}", fontSize=10, textColor=txt_c, alignment=TA_CENTER)),
            Paragraph(desc, S(f"D{g}", fontSize=10, textColor=txt_c)),
        ])

    sc_t = Table(scale_rows, colWidths=["12%", "15%", "20%", "53%"])
    sc_style = [
        ("BACKGROUND",    (0, 0), (-1, 0), C_HEADER),
        ("FONTSIZE",      (0, 0), (-1, -1), 10),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("GRID",          (0, 0), (-1, -1), 0.5, C_BORDER),
    ]
    for i, (g, _, _, _, hex_c) in enumerate(scale_data, 1):
        if g == grade:
            sc_style.append(("BACKGROUND", (0, i), (-1, i),
                              colors.HexColor(hex_c)))
        elif i % 2 == 0:
            sc_style.append(("BACKGROUND", (0, i), (-1, i), C_LIGHT_BG))
    sc_t.setStyle(TableStyle(sc_style))
    story.append(sc_t)
    story.append(Spacer(1, 20))

    # ── Footer ───────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=C_BORDER, spaceAfter=6))
    story.append(Paragraph(
        f"Generated: {gen_str} | AV Sync v4",
        footer_s
    ))

    doc.build(story)
    print(f"[PDF] Report saved → {filepath}")


def resolve_state(committed_voice, committed_lip, lip_frac,
                  ema_overlap, both_frames, voice_frames, now,
                  speaker_match, speaker_enrolled,
                  snap_speaker_similarity):
    global sync_pending_since, _offscreen_low_since
    global _ema_initialized, _ema_overlap
    global _offscreen_exit_since, _sync_confirm_counter
    global _speaker_mismatch_frames, _offscreen_confirm_since

    if not committed_voice:
        sync_pending_since       = None
        _offscreen_low_since     = None
        _sync_confirm_counter    = 0
        _speaker_mismatch_frames = 0
        _offscreen_confirm_since = None
        _ema_initialized         = False
        _ema_overlap             = 0.5
        return "SILENT"

    enough_evidence = voice_frames >= MIN_OVERLAP_FRAMES
    is_strong_lip   = committed_lip and lip_frac > LIP_STRONG_FRAC
    real_ratio      = (both_frames / voice_frames) if voice_frames > 0 else 0.0

    av_ok        = av_timestamps_aligned(now)
    sync_good    = av_ok and ema_overlap >= SYNC_THRESHOLD and is_strong_lip
    sync_bad     = ema_overlap < OFFSCREEN_THRESHOLD
    identity_ok  = (not speaker_enrolled) or speaker_match
    identity_bad = speaker_enrolled and not speaker_match

    if enough_evidence and sync_good and identity_ok:
        sync_pending_since       = None
        _offscreen_low_since     = None
        _speaker_mismatch_frames = 0
        _offscreen_confirm_since = None
        return "SPEAKING"

    if identity_bad:
        _speaker_mismatch_frames = min(
            _speaker_mismatch_frames + 1,
            SPEAKER_MISMATCH_FRAMES_THRESHOLD + 5
        )
    else:
        _speaker_mismatch_frames = max(0, _speaker_mismatch_frames - 1)

    persistent_mismatch = _speaker_mismatch_frames >= SPEAKER_MISMATCH_FRAMES_THRESHOLD

    if prev_state == "OFFSCREEN_AUDIO":
        speaker_ok = (not speaker_enrolled) or speaker_match
        exit_ok = (
            committed_voice
            and is_strong_lip
            and real_ratio >= REAL_SYNC_RATIO
            and ema_overlap >= SYNC_THRESHOLD
            and speaker_ok
        )
        if exit_ok:
            _sync_confirm_counter += 1
            if _offscreen_exit_since is None:
                _offscreen_exit_since = now
        else:
            _sync_confirm_counter = 0
            _offscreen_exit_since = None

        if (_sync_confirm_counter >= MIN_SYNC_FRAMES
                and _offscreen_exit_since is not None
                and (now - _offscreen_exit_since) >= OFFSCREEN_EXIT_SEC):
            _offscreen_confirm_since = None
            _offscreen_low_since     = None
            _sync_confirm_counter    = 0
            _offscreen_exit_since    = None
            sync_pending_since       = now
            print("[OFFSCREEN] Exited — returning to SYNC_PENDING")
            return "SYNC_PENDING"

        return "OFFSCREEN_AUDIO"

    if persistent_mismatch:
        return _enter_offscreen_if_sustained(
            f"persistent speaker mismatch ({_speaker_mismatch_frames}fr, "
            f"sim={snap_speaker_similarity:.2f})",
            now, enough_evidence)

    audio_only = committed_voice and not committed_lip
    if audio_only and enough_evidence and ema_overlap < OFFSCREEN_THRESHOLD:
        return _enter_offscreen_if_sustained(
            f"audio-only gate (ema={ema_overlap:.2f})",
            now, enough_evidence)

    if enough_evidence and sync_bad:
        return _enter_offscreen_if_sustained(
            f"low EMA (ema={ema_overlap:.2f})",
            now, enough_evidence)

    if not sync_bad and not persistent_mismatch:
        _offscreen_low_since     = None
        _offscreen_confirm_since = None

    return _make_pending(now)


# ── OVERLAY: clean, minimal ───────────────────────────────────────────────────
def _draw_pill(frame, x1, y1, x2, y2, color, alpha=0.75, radius=8):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def _label_color(state):
    return {
        "SPEAKING":        (50,  220,  80),
        "SILENT":          (160, 160, 200),
        "SYNC_PENDING":    (0,   200, 255),
        "OFFSCREEN_AUDIO": (80,  130, 255),
        "INITIALIZING":    (210, 210, 210),
    }.get(state, (210, 210, 210))


def _put_text(frame, text, pos, scale, color, thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(frame, text, pos, font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(frame, now, prev_state, fps,
                 committed_voice, committed_lip, stable_face,
                 speaker_enrolled, speaker_match_now,
                 spk_sim_now, spk_conf_now, spk_status_now,
                 enrolling_now, enroll_start_snap, clips_done,
                 cooldown_remaining, session_rating,
                 state_entered_at):

    h, w = frame.shape[:2]
    col  = _label_color(prev_state)
    PAD  = 10
    BG   = (12, 12, 20)

    # ── Top-left: state badge ────────────────────────────────────────────────
    state_label = prev_state.replace("_", " ")
    (tw, th), _ = cv2.getTextSize(state_label, cv2.FONT_HERSHEY_DUPLEX, 0.80, 2)
    badge_w = tw + 24
    _draw_pill(frame, PAD, PAD, PAD + badge_w, PAD + 36, BG, alpha=0.78)
    _put_text(frame, state_label, (PAD + 12, PAD + 26),
              0.80, col, 2, cv2.FONT_HERSHEY_DUPLEX)

    # ── Speaker line (just enrolled status / match) ──────────────────────────
    spk_y = PAD + 42
    if speaker_enrolled:
        spk_lbl = f"SPK  {'MATCH' if speaker_match_now else 'MISMATCH'}  conf={spk_conf_now:.2f}"
        spk_col = (70, 220, 110) if speaker_match_now else (80, 100, 240)
    else:
        spk_lbl = spk_status_now
        spk_col = (140, 140, 160)
    _draw_pill(frame, PAD, spk_y, PAD + badge_w + 100, spk_y + 18, BG, alpha=0.65)
    _put_text(frame, spk_lbl, (PAD + 8, spk_y + 13), 0.32, spk_col)

    # ── Top-right: FPS + score ───────────────────────────────────────────────
    r_col = (50, 210, 80) if session_rating >= 7.5 else \
            (30, 170, 240) if session_rating >= 5.0 else (80, 80, 220)
    fps_x = w - 120
    _draw_pill(frame, fps_x, PAD, w - PAD, PAD + 26, BG, alpha=0.68)
    _put_text(frame, f"{fps:.0f} fps", (fps_x + 8, PAD + 19), 0.40, (160, 160, 160))

    score_y = PAD + 30
    _draw_pill(frame, fps_x, score_y, w - PAD, score_y + 48, BG, alpha=0.70)
    _put_text(frame, "SCORE", (fps_x + 8, score_y + 16), 0.34, (160, 160, 160))
    _put_text(frame, f"{session_rating:.1f}/10", (fps_x + 8, score_y + 40),
              0.60, r_col, 2, cv2.FONT_HERSHEY_DUPLEX)

    # ── Enroll progress bar (bottom) ─────────────────────────────────────────
    if enrolling_now:
        enroll_elapsed = now - (enroll_start_snap or now)
        prog = min(enroll_elapsed / SPEAKER_ENROLL_SEC, 1.0)
        bar_y = h - 30
        _draw_pill(frame, PAD, bar_y - 18, w - PAD, h - PAD, BG, alpha=0.72)
        cv2.rectangle(frame, (PAD + 4, bar_y), (w - PAD - 4, bar_y + 10),
                      (30, 30, 45), -1)
        cv2.rectangle(frame, (PAD + 4, bar_y),
                      (PAD + 4 + int((w - PAD*2 - 8) * prog), bar_y + 10),
                      (0, 190, 255), -1)
        _put_text(frame,
                  f"ENROLLING {enroll_elapsed:.1f}/{SPEAKER_ENROLL_SEC:.0f}s  "
                  f"clip {clips_done+1}/{SPEAKER_ENROLL_CLIPS}",
                  (PAD + 8, bar_y - 4), 0.36, (0, 200, 255))
    elif 0 < clips_done < SPEAKER_ENROLL_CLIPS:
        remaining = SPEAKER_ENROLL_CLIPS - clips_done
        _draw_pill(frame, PAD, h - 26, 320, h - PAD, BG, alpha=0.68)
        _put_text(frame,
                  f"Clip {clips_done}/{SPEAKER_ENROLL_CLIPS} done — "
                  f"press E {remaining}x more",
                  (PAD + 8, h - 10), 0.36, (0, 180, 255))
    elif cooldown_remaining > 0:
        _draw_pill(frame, PAD, h - 26, 200, h - PAD, BG, alpha=0.68)
        _put_text(frame, f"Settling… {cooldown_remaining:.1f}s",
                  (PAD + 8, h - 10), 0.36, (0, 150, 200))


def main():
    global prev_state, state_entered_at, debug_mode
    global _enrolling, _enroll_start, _enroll_pcm, _speaker_status_msg
    global _my_embedding, _speaker_similarity, _speaker_confidence
    global _awaiting_enrollment_result, _enroll_embeddings
    global _enroll_cooldown_until
    global _session_start, _state_durations, _last_state_time, _pdf_saved
    global _offscreen_episodes, _current_offscreen_start

    voice_state = [False]; voice_on_s = [None]; voice_off_s = [None]
    lip_state   = [False]; lip_on_s   = [None]; lip_off_s   = [None]

    load_speaker_encoder()

    emb_thread = threading.Thread(target=embedding_worker, daemon=True)
    emb_thread.start()

    audio_thread = threading.Thread(target=audio_worker, daemon=True)
    audio_thread.start()

    mp_face   = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISPLAY_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(DISPLAY_WIDTH * 9 / 16))

    print("\n" + "=" * 60)
    print("  AV Sync — Active Speaker + Speaker Identity (v4 — ALL FIXES)")
    print("=" * 60)
    print("  Controls: q=quit  d=debug  E=enroll voice  P=save PDF report")
    print(f"  Enrollment: {SPEAKER_ENROLL_CLIPS} clips averaged (press E per clip)")
    print(f"  Threshold: {SPEAKER_SIM_THRESHOLD}  Mismatch frames: {SPEAKER_MISMATCH_FRAMES_THRESHOLD}")
    print(f"  Conf floor: {SPEAKER_CONF_FLOOR}  Adaptive margin: {SPEAKER_ADAPTIVE_MARGIN}")
    print(f"  SYNC_PENDING min dwell: {MIN_PENDING_TIME}s  AV drift guard: {AV_MAX_DRIFT_SEC*1000:.0f}ms")
    print(f"  Post-enroll cooldown: {ENROLL_COOLDOWN_SEC}s")
    print("=" * 60 + "\n")

    _session_start   = time.time()
    start_time       = _session_start
    state_entered_at = start_time
    _last_state_time = start_time
    prev_frame_time  = time.time()

    full_state_log = []

    try:
        while running.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()

            elapsed = now - prev_frame_time
            if elapsed < 1.0 / TARGET_FPS:
                time.sleep(1.0 / TARGET_FPS - elapsed)
            prev_frame_time = time.time()
            fps = 1.0 / max(elapsed, 0.001)

            if now - start_time < WARMUP_SEC:
                rem = WARMUP_SEC - (now - start_time)
                _draw_pill(frame, 8, 8, 290, 56, (12, 12, 20), alpha=0.80)
                cv2.putText(frame, f"CALIBRATING  {rem:.1f}s",
                            (18, 40), cv2.FONT_HERSHEY_DUPLEX, 0.80,
                            (0, 230, 230), 2, cv2.LINE_AA)
                cv2.imshow("AV Sync", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            h, w, _ = frame.shape
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results  = face_mesh.process(rgb)
            raw_lm   = (results.multi_face_landmarks[0].landmark
                        if results.multi_face_landmarks else None)

            stable_face, landmarks = update_face_persistence(raw_lm, now)

            lip_score = lip_ratio = raw_lip_ratio = lip_delta = lip_mar = 0.0
            if landmarks is not None:
                lip_score, lip_ratio, raw_lip_ratio, lip_delta, lip_mar = \
                    extract_lip_score(landmarks, w, h)
            else:
                lip_kalman.reset()

            with lock:
                lip_raw.append((now, lip_score))

            with lock:
                vad_snap = list(vad_raw)
                lip_snap = list(lip_raw)

            raw_voice, vad_frac = smooth_bool(vad_snap, VAD_THRESH, VAD_ON_FRAC,
                                              VAD_SMOOTH_SEC, now)
            raw_lip,   lip_frac = smooth_bool(lip_snap, LIP_THRESH, LIP_ON_FRAC,
                                              LIP_SMOOTH_SEC, now)

            vad_conf             = update_vad_confidence(raw_voice)
            committed_voice_conf = vad_conf > VAD_COMMIT_LEVEL

            committed_voice = hysteresis(committed_voice_conf, voice_state,
                                         voice_on_s, voice_off_s, VOICE_ON_HOLD, 0.3, now)
            committed_lip   = hysteresis(raw_lip, lip_state, lip_on_s,
                                         lip_off_s, LIP_ON_HOLD, 0.25, now)

            with lock:
                event_buf.append((now, committed_voice, committed_lip and stable_face))

            ema_overlap, both_frames, voice_frames = temporal_overlap(now)

            with lock:
                speaker_enrolled  = _my_embedding is not None
                speaker_match_now = _speaker_match
                spk_sim_now       = _speaker_similarity
                spk_conf_now      = _speaker_confidence
                spk_status_now    = _speaker_status_msg
                enrolling_now     = _enrolling
                cooldown_remaining = max(0.0, _enroll_cooldown_until - now)

            candidate = resolve_state(
                committed_voice, committed_lip, lip_frac,
                ema_overlap, both_frames, voice_frames, now,
                speaker_match_now, speaker_enrolled,
                snap_speaker_similarity=spk_sim_now,
            )

            if candidate != prev_state:
                new_state = candidate if dwell_ok(candidate, now) else prev_state
            else:
                new_state = prev_state

            if new_state != prev_state:
                if new_state == "OFFSCREEN_AUDIO":
                    _current_offscreen_start = now
                elif prev_state == "OFFSCREEN_AUDIO" and _current_offscreen_start is not None:
                    ep_dur = now - _current_offscreen_start
                    _offscreen_episodes.append((_current_offscreen_start, ep_dur))
                    _current_offscreen_start = None

                dt = now - _last_state_time
                _state_durations[prev_state] = _state_durations.get(prev_state, 0.0) + dt
                _last_state_time = now

                ts    = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                dwell = now - state_entered_at
                real  = (both_frames / voice_frames) if voice_frames > 0 else 0.0
                strong = committed_lip and lip_frac > LIP_STRONG_FRAC
                dyn_thresh = adaptive_sim_threshold()
                msg = (
                    f"[{ts}] {prev_state:>16s} → {new_state:<16s} "
                    f"| dwell={dwell:.2f}s "
                    f"| vad_conf={vad_conf:.2f}({vad_frac:.0%}) "
                    f"| lip={lip_frac:.0%}(strong={'Y' if strong else 'N'}) "
                    f"| ema={ema_overlap:.0%}({both_frames}/{voice_frames}fr) "
                    f"| real_sync={real:.0%} "
                    f"| spk_sim={spk_sim_now:.2f} conf={spk_conf_now:.2f} "
                    f"match={'Y' if speaker_match_now else 'N'} "
                    f"thresh={dyn_thresh:.2f} "
                    f"mismatch_frames={_speaker_mismatch_frames}"
                )
                print(msg)
                state_changes.append((datetime.now(), msg))
                full_state_log.append((datetime.now(), msg))
                state_entered_at = now
                prev_state = new_state

            dt_accum = now - _last_state_time
            _state_durations[prev_state] = _state_durations.get(prev_state, 0.0) + dt_accum
            _last_state_time = now

            session_rating = compute_session_rating(
                _state_durations, now - _session_start,
                speaker_enrolled, spk_conf_now, ema_overlap
            )
            _rating_history.append(session_rating)

            with lock:
                enroll_start_snap = _enroll_start
                clips_done        = len(_enroll_embeddings)

            draw_overlay(
                frame, now, prev_state, fps,
                committed_voice, committed_lip, stable_face,
                speaker_enrolled, speaker_match_now,
                spk_sim_now, spk_conf_now, spk_status_now,
                enrolling_now, enroll_start_snap, clips_done,
                cooldown_remaining, session_rating,
                state_entered_at
            )

            cv2.imshow("AV Sync", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            if key == ord('d'):
                debug_mode = not debug_mode
                print(f"[UI] debug_mode={'ON' if debug_mode else 'OFF'}")

            if key in (ord('p'), ord('P')):
                ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
                pdf_path = f"av_sync_report_{ts_str}.pdf"
                with lock:
                    se = _my_embedding is not None
                    sc = _speaker_confidence
                    ss = _speaker_similarity
                eps_copy = list(_offscreen_episodes)
                if _current_offscreen_start is not None:
                    eps_copy.append((_current_offscreen_start, now - _current_offscreen_start))
                generate_pdf_report(
                    pdf_path, _session_start,
                    dict(_state_durations), list(full_state_log),
                    session_rating, se, sc, ss, ema_overlap,
                    offscreen_episodes=eps_copy
                )
                _pdf_saved = True

            if key in (ord('e'), ord('E')):
                with lock:
                    already       = _enrolling
                    clips_already = len(_enroll_embeddings)

                if not already:
                    with lock:
                        if clips_already == 0:
                            _my_embedding      = None
                            _enroll_embeddings = []
                            drained = 0
                            while True:
                                try:
                                    embedding_result_q.get_nowait()
                                    drained += 1
                                except queue.Empty:
                                    break
                            if drained:
                                print(f"[SPEAKER] Drained {drained} stale result(s) before fresh enrollment")
                            while True:
                                try:
                                    embedding_request_q.get_nowait()
                                except queue.Empty:
                                    break

                        _enrolling                  = True
                        _enroll_start               = time.time()
                        _enroll_pcm                 = []
                        _enroll_cooldown_until      = 0.0
                        _awaiting_enrollment_result = True
                        _speaker_status_msg = (
                            f"Enrolling clip {clips_already + 1}/{SPEAKER_ENROLL_CLIPS} "
                            f"— speak for {SPEAKER_ENROLL_SEC:.0f}s…"
                        )
                    print(f"[SPEAKER] Enrollment clip {clips_already + 1}/"
                          f"{SPEAKER_ENROLL_CLIPS} started — speak for {SPEAKER_ENROLL_SEC:.0f}s")

    except KeyboardInterrupt:
        print("\n[MAIN] Interrupted.")
    finally:
        dt_final = time.time() - _last_state_time
        _state_durations[prev_state] = _state_durations.get(prev_state, 0.0) + dt_final

        if _current_offscreen_start is not None:
            _offscreen_episodes.append(
                (_current_offscreen_start, time.time() - _current_offscreen_start))

        total_sec = max(time.time() - _session_start, 1.0)
        with lock:
            se_f = _my_embedding is not None
            sc_f = _speaker_confidence
            ss_f = _speaker_similarity

        final_rating = compute_session_rating(
            _state_durations, total_sec, se_f, sc_f, ema_overlap
        )

        if not _pdf_saved:
            ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
            pdf_path = f"av_sync_report_{ts_str}.pdf"
            generate_pdf_report(
                pdf_path, _session_start,
                dict(_state_durations), full_state_log,
                final_rating, se_f, sc_f, ss_f, ema_overlap,
                offscreen_episodes=list(_offscreen_episodes)
            )

        running.clear()
        audio_thread.join(timeout=2.0)
        emb_thread.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()
        face_mesh.close()
        print(f"[MAIN] Session rating: {final_rating:.1f}/10")
        print("[MAIN] Stopped.")


if __name__ == "__main__":
    main()