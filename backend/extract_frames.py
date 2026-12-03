import cv2
from pathlib import Path

VIDEO_DIR = Path("test_videos")
OUT_DIR = Path("hard_negatives")
EVERY_N_SECONDS = 0.5           # har 2 second ka ek frame
SKIP = {"test1", "test2", "test3"}   # inhein evaluation ke liye bacha kar rakhein

OUT_DIR.mkdir(exist_ok=True)

for video in sorted(VIDEO_DIR.glob("*.mp4")):
    if video.stem in SKIP:
        continue
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = int(fps * EVERY_N_SECONDS)
    i = n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(OUT_DIR / f"{video.stem}_{n:04d}.jpg"), frame)
            n += 1
        i += 1
    cap.release()
    print(video.name, "->", n, "frames")