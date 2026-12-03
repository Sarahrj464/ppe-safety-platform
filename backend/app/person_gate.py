import numpy as np
from ultralytics import YOLO

person_model = YOLO("yolov8n.pt")   # COCO model, class 0 = person
person_model.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, verbose=False)


def person_boxes(frame):
    res = person_model.predict(frame, classes=[0], conf=0.35, imgsz=640, verbose=False)[0]
    return [[float(v) for v in b.xyxy[0]] for b in res.boxes]


def on_person_head(box, persons):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for px1, py1, px2, py2 in persons:
        ph = py2 - py1
        if px1 <= cx <= px2 and py1 - 0.05 * ph <= cy <= py1 + 0.35 * ph:
            return True
    return False


def gate_no_helmet(dets, persons):
    return [d for d in dets if d[0] != "no-helmet" or on_person_head(d[2], persons)]