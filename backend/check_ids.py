import cv2
from app.person_gate import person_boxes
from app.tracker import PersonTracker

cap = cv2.VideoCapture("test_videos/test2.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
step = max(int(fps / 5), 1)

frames = []
frame_no = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = frame_no / fps
    if t > 60:
        break
    if frame_no % step == 0:
        if frame.shape[1] > 1280:
            s = 1280 / frame.shape[1]
            frame = cv2.resize(frame, None, fx=s, fy=s)
        frames.append((t, person_boxes(frame)))
    frame_no += 1
cap.release()

print("max people in one frame:", max(len(b) for _, b in frames))

for iou_min, max_age in [(0.3, 2.0), (0.2, 5.0), (0.15, 5.0)]:
    tr = PersonTracker(iou_min=iou_min, max_age=max_age)
    for t, boxes in frames:
        tr.update(boxes, t)
    print(f"iou_min={iou_min} max_age={max_age} -> IDs created: {tr.next_id - 1}")