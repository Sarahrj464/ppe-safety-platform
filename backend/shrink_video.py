"""Bari (4K/1080p) video ko 960 px width par chhota karta hai, taake live demo smooth chale.

Chalane ka tareeqa (backend folder se):
    python shrink_video.py test_videos/test2.mp4 test_videos/test2_small.mp4

Original video ko chhua nahi jata. Ye sirf demo / GIF ke liye hai;
offline evaluation (test_all.py) original videos par hi chalayein.
"""
import sys

import cv2

TARGET_W = 960

if len(sys.argv) < 3:
    sys.exit("Use: python shrink_video.py <input> <output.mp4>")

src, dst = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    sys.exit("Input video open nahi hui")

fps = cap.get(cv2.CAP_PROP_FPS) or 25
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

if w <= TARGET_W:
    sys.exit(f"Video pehle se chhoti hai ({w}x{h}), shrink ki zaroorat nahi.")

new_w = TARGET_W
new_h = int(h * TARGET_W / w) // 2 * 2   # even number

out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (new_w, new_h))
if not out.isOpened():
    sys.exit("Output file nahi ban saki")

print(f"{w}x{h} -> {new_w}x{new_h}, fps={fps:.2f}, frames={total}")
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    out.write(cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA))
    n += 1
    if n % 100 == 0:
        print(f"  {n}/{total} frames")

cap.release()
out.release()
print(f"Ho gaya: {n} frames -> {dst}")