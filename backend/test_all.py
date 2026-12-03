import glob
import os
import collections
from app.video_processor import process_video, SNAPSHOT_DIR

# model ka naam (v2 ya v3) snapshots ke naam mein jata hai
TAG = os.path.basename(os.getenv("PPE_MODEL", "v2_n640_best.pt")).split("_")[0]

for v in sorted(glob.glob("test_videos/*.mp4")):
    stem = os.path.splitext(os.path.basename(v))[0]

    # isi model aur isi video ke purane snapshots saaf karo
    for old in SNAPSHOT_DIR.glob(f"{TAG}_{stem}_*.jpg"):
        old.unlink()

    events = process_video(v, f"{TAG}_{stem}")
    c = collections.Counter(e["violation_type"] for e in events)
    print(os.path.basename(v), len(events), dict(c))