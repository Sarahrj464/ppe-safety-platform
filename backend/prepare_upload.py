import shutil
from pathlib import Path
from ultralytics import YOLO

model = YOLO("models/v2_n640_best.pt")
IMAGES = Path("curated")
LABELS = Path("runs/detect/prelabel/run/labels")
OUT = Path("upload_v3")

if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir()

with_label = 0
for img in sorted(IMAGES.glob("*.jpg")):
    shutil.copy(img, OUT / img.name)
    lbl = LABELS / f"{img.stem}.txt"
    if lbl.exists():
        shutil.copy(lbl, OUT / lbl.name)
        with_label += 1

names = [model.names[i] for i in sorted(model.names)]
(OUT / "data.yaml").write_text(f"nc: {len(names)}\nnames: {names}\n")
print("classes:", names)
print("images:", len(list(IMAGES.glob('*.jpg'))), "| with labels:", with_label)