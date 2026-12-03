import cv2
from pathlib import Path
from .detector import model, VIOLATION_THRESHOLDS
from .person_gate import person_boxes, gate_no_helmet
from .tracker import PersonTracker

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "uploads" / "snapshots"
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

IMGSZ = 640
SAMPLES_PER_SECOND = 5
MAX_SECONDS = 60
MATCH_DISTANCE = 1.2     # sirf fallback tracking ke liye
FORGET_SECONDS = 20      # sirf fallback tracking ke liye
MIN_HITS = 3             # alert se pehle kam az kam itni dafa nazar aana zaroori
MIN_MATCH_PIXELS = 100
MIN_BOX_HEIGHT_RATIO = {"no-helmet": 0.03, "no-vest": 0.06}


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + \
             (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def _same_person(a, b):
    if _iou(a, b) > 0.1:
        return True
    ax, ay = _center(a)
    bx, by = _center(b)
    size = max(a[2] - a[0], b[2] - b[0], a[3] -
               a[1], b[3] - b[1], MIN_MATCH_PIXELS)
    dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    return dist < size * MATCH_DISTANCE


def _overlap_ratio(box, other):
    ix1, iy1 = max(box[0], other[0]), max(box[1], other[1])
    ix2, iy2 = min(box[2], other[2]), min(box[3], other[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    return inter / area if area > 0 else 0


def _person_for(box, tracked):
    """Violation box ka center jis insaan ke box ke andar ho, us ki ID.
    Kai insaan hon to sab se chhota box. Koi na ho to None."""
    cx, cy = _center(box)
    best = None
    for pid, pb in tracked:
        if pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]:
            area = (pb[2] - pb[0]) * (pb[3] - pb[1])
            if best is None or area < best[1]:
                best = (pid, area)
    return best[0] if best else None


def _draw_alert(frame, box, label):
    """Frame ki COPY par sirf ek box aur bara label banata hai."""
    img = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in box]
    h = img.shape[0]
    thick = max(3, h // 150)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), thick)

    scale = max(0.8, h / 700)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    ty = max(y1 - 8, th + 8)
    cv2.rectangle(img, (x1, ty - th - 6),
                  (x1 + tw + 8, ty + 4), (0, 0, 255), -1)
    cv2.putText(img, label, (x1 + 4, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return img


def process_video(video_path: str, video_id: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(int(fps / SAMPLES_PER_SECOND), 1)

    person_tracker = PersonTracker(iou_min=0.2, max_age=5.0)
    person_hits = {}        # (insaan ID, violation) -> kitni dafa dikha
    person_alerted = set()  # jin par alert ja chuka
    tracks = []             # purana box-based tracking, jin ka insaan na mile
    events = []
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_no / fps
        if t > MAX_SECONDS:
            break

        if frame_no % step == 0:
            print(f"processing {t:.1f}s ...")
            if frame.shape[1] > 1280:
                scale = 1280 / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale)

            res = model.predict(frame, conf=0.1, imgsz=IMGSZ, verbose=False)[0]
            dets = [(model.names[int(b.cls)], float(b.conf), [float(v) for v in b.xyxy[0]])
                    for b in res.boxes]

            persons = person_boxes(frame)
            tracked = person_tracker.update(persons, t)
            dets = gate_no_helmet(dets, persons)

            vest_boxes = [b for n, c, b in dets if n == "vest" and c >= 0.3]
            helmet_boxes = [b for n, c,
                b in dets if n == "helmet" and c >= 0.5]
            frame_keys = set()

            for name, conf, box in sorted(dets, key=lambda d: d[1], reverse=True):
                if name not in VIOLATION_THRESHOLDS or conf < VIOLATION_THRESHOLDS[name]:
                    continue
                if (box[3] - box[1]) < frame.shape[0] * MIN_BOX_HEIGHT_RATIO.get(name, 0.06):
                    continue
                if name == "no-vest" and any(_overlap_ratio(box, vb) > 0.5 for vb in vest_boxes):
                    continue
                if name == "no-helmet" and any(_overlap_ratio(box, hb) > 0.5 for hb in helmet_boxes):
                    continue

                pid = _person_for(box, tracked)
                if pid is not None:
                    key = (pid, name)
                    if key in frame_keys:      # is frame mein pehle ginti ho chuki
                        continue
                    frame_keys.add(key)
                    person_hits[key] = person_hits.get(key, 0) + 1
                    fire = key not in person_alerted and person_hits[key] >= MIN_HITS
                    if fire:
                        person_alerted.add(key)
                else:
                    # insaan nahi mila: purana box-based tracking
                    track = next((tr for tr in tracks
                                  if tr["type"] == name and _same_person(tr["box"], box)), None)
                    if track:
                        track["box"] = box
                        track["last_seen"] = t
                        track["hits"] += 1
                    else:
                        track = {"type": name, "box": box, "last_seen": t,
                                 "hits": 1, "alerted": False}
                        tracks.append(track)
                    fire = not track["alerted"] and track["hits"] >= MIN_HITS
                    if fire:
                        track["alerted"] = True

                if fire:
                    snap_img = _draw_alert(frame, box, f"{name} {conf:.2f}")
                    who = f"p{pid}" if pid is not None else "px"
                    n = len(events) + 1
                    fname = f"{video_id}_{int(t)}s_{name}_{who}_{n}.jpg"
                    snap = SNAPSHOT_DIR / fname
                    cv2.imwrite(str(snap), snap_img)
                    events.append({
                        "violation_type": name,
                        "confidence": round(conf, 2),
                        "video_time": round(t, 1),
                        "snapshot": str(snap),
                    })

            tracks = [tr for tr in tracks if t - tr["last_seen"] <= FORGET_SECONDS]
        frame_no += 1

    cap.release()
    return events