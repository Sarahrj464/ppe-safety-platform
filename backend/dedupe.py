import cv2
import shutil
from pathlib import Path

SRC = Path("hard_negatives")
DST = Path("curated")
THRESH = 28            # bada = zyada frames hatengi
MAX_PER_VIDEO = 20     # ek video se zyada se zyada itni

if DST.exists():
    shutil.rmtree(DST)         # purani frames saaf
DST.mkdir()

by_video = {}
for p in sorted(SRC.glob("*.jpg")):
    by_video.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)

total = 0
for video, paths in by_video.items():
    kept, prev = [], None
    for p in paths:
        small = cv2.resize(cv2.imread(str(p), 0), (64, 64)).astype("float32")
        if prev is None or abs(small - prev).mean() > THRESH:
            kept.append(p)
            prev = small
    if len(kept) > MAX_PER_VIDEO:
        step = len(kept) / MAX_PER_VIDEO
        kept = [kept[int(i * step)] for i in range(MAX_PER_VIDEO)]
    for p in kept:
        shutil.copy(p, DST / p.name)
    print(video, len(paths), "->", len(kept))
    total += len(kept)

print("kept", total)