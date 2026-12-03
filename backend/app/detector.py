import os
from ultralytics import YOLO
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent      # backend/
_env = os.getenv("PPE_MODEL")
MODEL_PATH = Path(_env) if _env else BASE_DIR / "models" / "v3_n640_best.pt"
if not MODEL_PATH.is_absolute():
    MODEL_PATH = BASE_DIR / MODEL_PATH
model = YOLO(str(MODEL_PATH))
print("MODEL LOADED:", MODEL_PATH)

# Har violation class ka alag threshold (no-helmet kamzor class hai)
VIOLATION_THRESHOLDS = {
    "no-helmet": 0.20,
    "no-vest": 0.55,
}

# helmet/vest ko "safe" tabhi maanein jab bharosa zyada ho
SAFE_CONF = 0.6


def helmet_is_plausible(helmet_box, vest_boxes):
    """Helmet tab sahi maana jaye jab woh kisi vest ke upar, usi horizontal range mein ho."""
    hx1, hy1, hx2, hy2 = helmet_box
    h_center_x = (hx1 + hx2) / 2
    for vx1, vy1, vx2, vy2 in vest_boxes:
        vest_w = vx2 - vx1
        vest_h = vy2 - vy1
        within_x = vx1 - vest_w * 0.3 <= h_center_x <= vx2 + vest_w * 0.3
        above_vest = hy2 <= vy1 + vest_h * 0.25
        close_enough = (vy1 - hy2) < vest_h * 1.0
        if within_x and above_vest and close_enough:
            return True
    return False


def detect_violations(image_path: str):
    results = model.predict(image_path, conf=0.1, verbose=False)
    boxes = results[0].boxes

    dets = []
    for b in boxes:
        name = model.names[int(b.cls)]
        conf = float(b.conf)
        xyxy = [float(v) for v in b.xyxy[0]]
        dets.append((name, conf, xyxy))

    vest_boxes = [box for n, c, box in dets if n == "vest" and c >= 0.5]

    safe_helmet = any(
        n == "helmet" and c >= SAFE_CONF and helmet_is_plausible(box, vest_boxes)
        for n, c, box in dets
    )
    safe_vest = any(n == "vest" and c >= SAFE_CONF for n, c, box in dets)

    violations = []
    for name, conf, box in dets:
        if name == "no-helmet" and conf >= VIOLATION_THRESHOLDS["no-helmet"] and not safe_helmet:
            violations.append({"violation_type": name, "confidence": round(conf, 2), "box": [round(x) for x in box]})
        if name == "no-vest" and conf >= VIOLATION_THRESHOLDS["no-vest"] and not safe_vest:
            violations.append({"violation_type": name, "confidence": round(conf, 2), "box": [round(x) for x in box]})
    return violations