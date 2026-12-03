from datetime import datetime
import threading
import traceback
import uuid
import time
import numpy as np
import cv2
from collections import deque
import os
import torch

from .person_gate import person_boxes, gate_no_helmet
from .tracker import PersonTracker
from .video_processor import (
    IMGSZ, SNAPSHOT_DIR, FORGET_SECONDS, MIN_HITS, MIN_BOX_HEIGHT_RATIO,
    _same_person, _overlap_ratio, _draw_alert, _person_for,
)
from .database import SessionLocal, Violation
from .detector import model, VIOLATION_THRESHOLDS
torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
cv2.setNumThreads(1)   # OpenCV ke extra threads PyTorch se CPU ke liye na ladein

model.predict(np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8),
              imgsz=IMGSZ, verbose=False)
try:
    person_boxes(np.zeros((540, 960, 3), dtype=np.uint8))  # person model abhi load ho jaye
except Exception:
    traceback.print_exc()

MAX_WIDTH = 960
INFER_MIN_GAP = 0.2    # do inference ke beech kam az kam itna waqt
IDLE_RATIO = 0.5       # inference jitna waqt le, uska itna hissa aaram (CPU ko saans)
LOG_INFER = False       # test ke baad False kar dein
MAX_DISPLAY_FPS = 30   # isse zyada fps wali video mein beech ki frames chhor di jati hain
DEBUG_OVERLAY = False   # video ke neeche version, video-time aur wall-time dikhata hai (test ke baad False)
DELAY_SEC = 1.0        # video itni der se dikhegi, taake boxes sahi frame par lagein
                       # (agar boxes peeche lagein ya [infer] 0.6s se upar ho to 1.5 karein)
SAFE_SHOW_CONF = 0.5   # helmet/vest ka box tab dikhao jab confidence itna ho
MIN_HITS_BY_TYPE = {"no-helmet": 2}

_lock = threading.Lock()
_infer_lock = threading.Lock()
_recent = []
current_session = {"id": None}


def clear_events():
    with _lock:
        _recent.clear()


def get_current_session():
    return current_session["id"]


def get_recent_events():
    with _lock:
        return list(reversed(_recent))


def _push(ev):
    with _lock:
        _recent.append(ev)
        del _recent[:-30]


def _jpeg(img):
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


def _message_frame(text):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.putText(img, text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    return img


def _enhance(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- drawing

LABELS = {"no-helmet": "NO HELMET", "no-vest": "NO VEST",
          "helmet": "HELMET", "vest": "VEST"}

SHOW_SAFE_LABELS = True
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _tag(frame, text, x, y1, color, scale, placed, inside=False):
    """Box ke upar (ya andar) naam ki patti. Aapas mein takraye to oopar khisak jati hai."""
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    w, h = tw + 8, th + 8
    x = max(0, min(int(x), frame.shape[1] - w))
    y = int(y1) + 2 if inside else int(y1) - h
    y = max(0, y)
    for _ in range(5):
        if any(x < c and x + w > a and y < d and y + h > b for a, b, c, d in placed):
            y = max(0, y - h - 2)
        else:
            break
    placed.append((x, y, x + w, y + h))
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    cv2.putText(frame, text, (x + 4, y + th + 3), FONT, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def _draw_boxes(frame, dets):
    placed = []
    safe, bad = [], []
    for name, conf, box in dets:
        if name in VIOLATION_THRESHOLDS:
            if conf >= VIOLATION_THRESHOLDS[name]:
                bad.append((name, conf, box))
        elif conf >= SAFE_SHOW_CONF:
            safe.append((name, conf, box))

    # pehle safe (patle boxes, chhote naam), phir violations upar se
    for name, conf, box in safe:
        x1, y1, x2, y2 = [int(v) for v in box]
        color = (94, 197, 34)                      # green (BGR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        if SHOW_SAFE_LABELS:
            _tag(frame, f"{LABELS.get(name, name)} {int(conf * 100)}%",
                 x1, y1, color, 0.4, placed, inside=True)

    # left se right
    for name, conf, box in sorted(bad, key=lambda d: d[2][0]):
        x1, y1, x2, y2 = [int(v) for v in box]
        color = (68, 68, 239)                      # red (BGR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        _tag(frame, f"{LABELS.get(name, name)} {int(conf * 100)}%",
             x1, y1, color, 0.55, placed)


# ----------------------------------------------------------------- alerts

def _make_alert(frame, name, conf, box, t, zone, session_id):
    """Snapshot abhi banao (frame wahi hai), lekin DB aur card baad mein."""
    img = _draw_alert(frame, box, f"{name} {conf:.2f}")
    fname = f"live_{int(time.time())}_{name}_{uuid.uuid4().hex[:6]}.jpg"
    path = SNAPSHOT_DIR / fname
    cv2.imwrite(str(path), img)
    return {
        "violation_type": name,
        "confidence": round(conf, 2),
        "zone": zone,
        "snapshot": fname,
        "path": str(path),
        "video_time": round(t, 1),
        "session_id": session_id,
    }


def _commit_alert(ev):
    """Jab uski frame screen par dikh jaye, tab DB mein likho aur card dikhao."""
    print("ALERT:", ev["violation_type"], ev["confidence"])
    db = SessionLocal()
    try:
        db.add(Violation(
            violation_type=ev["violation_type"],
            confidence=ev["confidence"],
            camera_zone=ev["zone"],
            image_path=ev["path"],
            video_time=ev["video_time"],
            session_id=ev["session_id"],
        ))
        db.commit()
    finally:
        db.close()

    _push({
        "violation_type": ev["violation_type"],
        "confidence": ev["confidence"],
        "zone": ev["zone"],
        "time": datetime.now().strftime("%H:%M:%S"),
        "snapshot": ev["snapshot"],
        "session_id": ev["session_id"],
        "ts": int(time.time()),
    })


def _check_alerts(frame, dets, tracks, t, tracked, person_hits, person_alerted):
    """Naye alerts ki list (name, conf, box). Khud save nahi karta."""
    fired = []
    frame_keys = set()
    vests = [b for n, c, b in dets if n == "vest" and c >= 0.3]
    helmets = [b for n, c, b in dets if n == "helmet" and c >= 0.5]
    for name, conf, box in sorted(dets, key=lambda d: d[1], reverse=True):
        if name not in VIOLATION_THRESHOLDS or conf < VIOLATION_THRESHOLDS[name]:
            continue
        if (box[3] - box[1]) < frame.shape[0] * MIN_BOX_HEIGHT_RATIO.get(name, 0.06):
            continue
        if name == "no-vest" and any(_overlap_ratio(box, v) > 0.5 for v in vests):
            continue
        if name == "no-helmet" and any(_overlap_ratio(box, h) > 0.5 for h in helmets):
            continue

        need = MIN_HITS_BY_TYPE.get(name, MIN_HITS)
        pid = _person_for(box, tracked)
        if pid is not None:
            key = (pid, name)
            if key in frame_keys:
                continue
            frame_keys.add(key)
            person_hits[key] = person_hits.get(key, 0) + 1
            fire = key not in person_alerted and person_hits[key] >= need
            if fire:
                person_alerted.add(key)
        else:
            track = next((tr for tr in tracks
                          if tr["type"] == name and _same_person(tr["box"], box)), None)
            if track:
                track["box"] = box
                track["last_seen"] = t
                track["hits"] += 1
            else:
                track = {"type": name, "box": box,
                         "last_seen": t, "hits": 1, "alerted": False}
                tracks.append(track)
            fire = not track["alerted"] and track["hits"] >= need
            if fire:
                track["alerted"] = True

        if fire:
            fired.append((name, conf, box))
    return fired


# ----------------------------------------------------------------- stream

def gen_frames(source: str, zone: str, loop: bool = False):
    session_id = uuid.uuid4().hex[:8]
    current_session["id"] = session_id
    print("STREAM START:", source, session_id)
    t_open = time.time()
    last_yield = t_open
    first_shown = False
    is_cam = str(source).isdigit()
    if is_cam:
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        yield _jpeg(_message_frame(f"Cannot open source: {source}"))
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    print("VIDEO:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "raw_fps", src_fps,
          "frames", int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    # pehle "fps > 60 to 25 maan lo" tha: 120 fps wali video 25 fps ki raftar se
    # chalti thi aur kai guna tez nazar aati thi
    if src_fps < 1 or src_fps > (60 if is_cam else 300):
        src_fps = 25
    step = 1 if is_cam else max(1, round(src_fps / MAX_DISPLAY_FPS))
    fps = src_fps / step           # jitni fps par hum frames dikhate hain
    print("FPS used:", round(fps, 1), "| har", step, "frame mein se 1 dikhegi")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    state = {"frame": None, "fid": 0, "t": 0.0, "stop": False, "reset": False}
    hist = deque(maxlen=300)      # (fid, dets): har inference ke baad
    pending = deque()             # (fid, alert): jin ki frame abhi screen par nahi pahunchi
    st_lock = threading.Lock()
    tracks = []
    ptracker = PersonTracker(iou_min=0.2, max_age=5.0)
    person_hits = {}
    person_alerted = set()

    def worker():
        seen = 0
        while not state["stop"]:
            with st_lock:
                fid, frame, t = state["fid"], state["frame"], state["t"]
                do_reset = state["reset"]
                state["reset"] = False
            if do_reset:
                tracks.clear()
                ptracker.tracks.clear()
                ptracker.next_id = 1
                person_hits.clear()
                person_alerted.clear()
            if frame is None or fid == seen:
                time.sleep(0.01)
                continue
            seen = fid
            t0 = time.time()
            try:
                with _infer_lock:
                    res = model.predict(
                        _enhance(frame), conf=0.1, imgsz=IMGSZ, verbose=False)[0]
                dets = [(model.names[int(b.cls)], float(b.conf), [float(v) for v in b.xyxy[0]])
                        for b in res.boxes]
                with _infer_lock:
                    persons = person_boxes(frame)
                tracked = ptracker.update(persons, t)
                dets = gate_no_helmet(dets, persons)
                fired = _check_alerts(
                    frame, dets, tracks, t, tracked, person_hits, person_alerted)
                events = [_make_alert(frame, n, c, b, t, zone, session_id)
                          for n, c, b in fired]
                tracks[:] = [tr for tr in tracks
                             if t - tr["last_seen"] <= FORGET_SECONDS]
                with st_lock:
                    hist.append((fid, dets))
                    for ev in events:
                        pending.append((fid, ev))
            except Exception:
                traceback.print_exc()
            spent = time.time() - t0
            if LOG_INFER:
                print(f"[infer] {spent:.2f}s")
            # inference jitna le, uska IDLE_RATIO hissa aaram (kam az kam INFER_MIN_GAP),
            # taake display loop ko CPU mile aur video ruke nahi
            time.sleep(max(INFER_MIN_GAP, spent * IDLE_RATIO))

    threading.Thread(target=worker, daemon=True).start()

    def release(upto_fid):
        ready = []
        with st_lock:
            while pending and pending[0][0] <= upto_fid:
                ready.append(pending.popleft()[1])
        for ev in ready:
            _commit_alert(ev)

    def render(show_fid, show_frame):
        release(show_fid)             # alert tab aaye jab uski frame dikhe
        img = show_frame.copy()
        with st_lock:
            snap = list(hist)
        if snap:
            best = min(snap, key=lambda h: abs(h[0] - show_fid))
            if abs(best[0] - show_fid) <= int(fps * 1.5):
                _draw_boxes(img, best[1])
        if DEBUG_OVERLAY:
            txt = (f"live.py v3 | src {src_w}x{src_h} | "
                   f"video {show_fid / fps:.1f}s | wall {time.time() - t_open:.1f}s")
            cv2.putText(img, txt, (10, img.shape[0] - 12), FONT, 0.55,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (10, img.shape[0] - 12), FONT, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return _jpeg(img)

    lag = max(int(fps * DELAY_SEC), 1)
    # (fid, frame): dikhne wali frames ki qatar
    buf = deque(maxlen=lag + 1)
    start = time.time()
    idx = 0
    try:
        while True:
            # NOTE: pehle yahan "peeche reh gaye to frames skip karo" wala block tha.
            # Wohi har ruk jane ko achanak jump bana raha tha, isliye hata diya.
            for _ in range(step - 1):        # high-fps video: beech ki frames chhor do
                cap.grab()
            ok, frame = cap.read()
            if not ok:
                if is_cam or not loop:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                with st_lock:
                    state["reset"] = True
                start, idx = time.time(), 0
                continue
            idx += 1

            t = (idx / fps) if not is_cam else (time.time() - start)
            if frame.shape[1] > MAX_WIDTH:
                s = MAX_WIDTH / frame.shape[1]
                frame = cv2.resize(frame, None, fx=s, fy=s)

            with st_lock:
                state["frame"] = frame.copy()
                state["fid"] += 1
                state["t"] = t
                cur_fid = state["fid"]

            buf.append((cur_fid, frame))
            if len(buf) > lag:               # qatar bhar jaye tab dikhana shuru
                show_fid, show = buf[0]
                now = time.time()
                if not first_shown:
                    first_shown = True
                    print(f"[startup] pehli frame {now - t_open:.1f}s baad")
                elif now - last_yield > 0.3:
                    print(f"[stall] display {now - last_yield:.2f}s ruka")
                last_yield = now
                yield render(show_fid, show)

            if not is_cam:
                wait = start + idx / fps - time.time()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -0.2:
                    # CPU peeche reh gayi: clock aage khiskao, frames skip na karo.
                    # Video thori slow hogi lekin jump nahi karegi.
                    start = time.time() - idx / fps

        print(f"[done] {idx} frames, {time.time() - t_open:.1f}s mein "
              f"(video lagbhag {idx / fps:.1f}s ki)")
        # video khatam: qatar mein bachi hui frames bhi dikhayein
        for show_fid, show in list(buf)[1:]:
            yield render(show_fid, show)
            time.sleep(1 / fps)
        release(10 ** 9)
    finally:
        state["stop"] = True
        cap.release()