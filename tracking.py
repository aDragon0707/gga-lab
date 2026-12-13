"""Keep reliable legacy centroids, fall back to shape and motion on new palettes."""
from io import BytesIO

import numpy as np
from PIL import Image
from controller import detect as legacy_centers


def components(mask):
    """Run-length connected components with 8-neighbour adjacency."""
    left = np.zeros((mask.shape[0], 1), dtype=bool)
    padded = np.concatenate((left, mask, left), axis=1)
    ys, xs = np.nonzero(padded[:, 1:] != padded[:, :-1])
    groups = {}
    prev, row = [], []
    last = -2
    for i in range(0, len(xs), 2):
        y, a, b = int(ys[i]), int(xs[i]), int(xs[i+1])
        if y != last:
            prev, row = (row if y == last + 1 else []), []
            last = y
        overlap = {k for lo, hi, k in prev if a <= hi and lo <= b}
        k = min(overlap, default=i)
        records = groups.setdefault(k, [])
        records.append((a, b, y))
        for other in overlap - {k}:
            records.extend(groups.pop(other))
            prev = [(l, r, k if g == other else g) for l, r, g in prev]
            row = [(l, r, k if g == other else g) for l, r, g in row]
        row.append((a, b, k))

    for runs in groups.values():
        l, r = min(a for a, _, _ in runs), max(b for _, b, _ in runs)
        top, bottom = min(y for _, _, y in runs), max(y for _, _, y in runs)
        w, h = r - l, bottom - top + 1
        if min(w, h) >= 5 and max(w, h) <= 20 and abs(w - h) <= 3:
            fill = sum(b-a for a, b, _ in runs) / (w*h)
            yield np.array(((l+r-1)/2, (top+bottom)/2)), fill


class ShapeTracker:
    def __init__(self):
        self.player = self.goal = None
        self.motion = np.zeros(2)

    def detect(self, jpeg):
        with Image.open(BytesIO(jpeg)) as img:
            rgb = np.asarray(img.convert("RGB"))
        # Require evidence of BOTH familiar sprites before trusting colour.
        # When only a square remains, use shape tracking (the goal may be new).
        r, g, b = rgb.transpose(2, 0, 1)
        if (np.count_nonzero((r < 75) & (g > 200) & (b > 205)) >= 25
                and np.count_nonzero((r > 220) & (g > 180) & (b < 90)) >= 25):
            pos, goal = legacy_centers(jpeg)
            self.motion = pos-self.player if self.player is not None else np.zeros(2)
            self.player, self.goal = pos, goal
            return pos, goal
        bright = np.maximum(np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
        blobs = list(components(bright > 170))
        if not blobs:
            self.player = self.goal = None
            self.motion = np.zeros(2)
            return None, None

        def distance(p, ref):
            return 0 if ref is None else min(float(np.linalg.norm(p-ref))/32, 1.)

        expected = None if self.player is None else self.player + .45*self.motion
        # A square fills its bounding box, a circle leaves corners unoccupied.
        pos, fill = min(blobs, key=lambda b: abs(1-b[1]) + .10*distance(b[0], expected))
        if fill < .88:
            self.player = None
            self.motion = np.zeros(2)
            return None, None
        discs = [(p,f) for p,f in blobs if p is not pos and .52 < f < .91]
        goal = min(discs, key=lambda b: abs(.78-b[1]) + .1*distance(b[0], self.goal))[0] if discs else None
        self.motion = pos-self.player if self.player is not None else np.zeros(2)
        self.player, self.goal = pos, goal
        return pos, goal
