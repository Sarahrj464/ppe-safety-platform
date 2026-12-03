import argparse
import csv
import time
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("--dir", default="uploads/snapshots")
p.add_argument("--minutes", type=float, default=30,
               help="sirf pichle N minute ke snapshots")
p.add_argument("--contains", default="", help="file ke naam mein ye text ho")
p.add_argument("--out", default="review.csv")
p.add_argument("--exclude", default="live_",
               help="is text wali files chhor do")
a = p.parse_args()

cutoff = time.time() - a.minutes * 60
files = sorted(
    (f for f in Path(a.dir).glob("*.jpg")
     if f.stat().st_mtime >= cutoff
     and a.contains in f.name
     and (not a.exclude or a.exclude not in f.name)),
    key=lambda f: f.stat().st_mtime,
)
print(len(files), "snapshots")

rows = []
for i, f in enumerate(files, 1):
    img = cv2.imread(str(f))
    if img is None:
        continue
    s = min(1.0, 1100 / img.shape[1])
    img = cv2.resize(img, None, fx=s, fy=s)
    cv2.putText(img, f.name, (10, img.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.imshow("review", img)
    k = cv2.waitKey(0) & 0xFF
    if k == ord("q"):
        break
    if k == ord("y"):
        rows.append((f.name, "correct"))
    elif k == ord("n"):
        rows.append((f.name, "wrong"))
cv2.destroyAllWindows()

with open(a.out, "w", newline="") as fh:
    csv.writer(fh).writerows([("file", "verdict"), *rows])

ok = sum(v == "correct" for _, v in rows)
print(f"reviewed {len(rows)} | correct {ok} | precision {ok / len(rows):.0%}" if rows else "nothing reviewed")
