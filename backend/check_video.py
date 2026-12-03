"""Kisi bhi video ki fps, frames aur decode speed check karta hai.

Chalane ka tareeqa (backend folder se):
    python check_video.py test_videos/test2.mp4
"""
import sys
import time

import cv2

if len(sys.argv) < 2:
    sys.exit("Use: python check_video.py <video path>")

cap = cv2.VideoCapture(sys.argv[1])
if not cap.isOpened():
    sys.exit("Video open nahi hui")

fps = cap.get(cv2.CAP_PROP_FPS)
total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
dur = total / fps if fps else 0
print(f"REPORTED : {w}x{h}, fps={fps:.2f}, frames={int(total)}, duration={dur:.1f}s")

n, last_ms = 0, 0.0
t0 = time.time()
while cap.grab():
    n += 1
    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    if ms:
        last_ms = ms
took = time.time() - t0
print(f"DECODED  : {n} frames, last timestamp={last_ms / 1000:.1f}s")
print(f"SPEED    : decode {n / max(took, 1e-6):.0f} frames/sec (took {took:.1f}s)")