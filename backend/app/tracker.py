def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


class PersonTracker:
    """Har insaan ko ek ID deta hai (box ki overlap se)."""

    def __init__(self, iou_min=0.3, max_age=2.0):
        self.iou_min = iou_min    # itni overlap ho to "wohi insaan"
        self.max_age = max_age    # itne second nazar na aaye to ID bhool jao
        self.next_id = 1
        self.tracks = {}          # id -> {"box": ..., "last_seen": ...}

    def update(self, boxes, t):
        """boxes: [[x1,y1,x2,y2], ...], t: second mein waqt.
        Wapas deta hai: [(id, box), ...] boxes ki usi tarteeb mein."""
        pairs = []
        for tid, tr in self.tracks.items():
            for j, b in enumerate(boxes):
                s = _iou(tr["box"], b)
                if s >= self.iou_min:
                    pairs.append((s, tid, j))
        pairs.sort(reverse=True)  # sab se zyada overlap pehle

        used_tracks, used_boxes, ids = set(), set(), {}
        for s, tid, j in pairs:
            if tid in used_tracks or j in used_boxes:
                continue
            used_tracks.add(tid)
            used_boxes.add(j)
            self.tracks[tid] = {"box": boxes[j], "last_seen": t}
            ids[j] = tid

        for j, b in enumerate(boxes):
            if j not in used_boxes:      # naya insaan
                ids[j] = self.next_id
                self.tracks[self.next_id] = {"box": b, "last_seen": t}
                self.next_id += 1

        self.tracks = {k: v for k, v in self.tracks.items()
                       if t - v["last_seen"] <= self.max_age}
        return [(ids[j], boxes[j]) for j in range(len(boxes))]