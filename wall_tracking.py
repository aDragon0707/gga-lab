"""E10 retries a missed player using chroma and local pixel support."""
from io import BytesIO

import numpy as np
from PIL import Image

from adaptive import Adaptive
from tracking import ShapeTracker, components


def supported_foreground(rgb):
    """Exclude near-neutral edges and isolated diagonal JPEG speckles."""
    red, green, blue = rgb.transpose(2, 0, 1)
    high = np.maximum(np.maximum(red, green), blue)
    low = np.minimum(np.minimum(red, green), blue)
    mask = (high > 170) & (high - low > 90)
    # Keep a pixel only if it has at least one horizontal or vertical neighbour.
    padded = np.pad(mask, 1)
    return mask & (padded[1:-1, :-2] | padded[1:-1, 2:]
                   | padded[:-2, 1:-1] | padded[2:, 1:-1])


class WallTracker(ShapeTracker):
    retried = False

    def detect(self, jpeg):
        pos, goal = super().detect(jpeg)
        self.retried = pos is None
        if not self.retried:
            return pos, goal

        # Decode a second time only on misses. E08 already reset velocity.
        with Image.open(BytesIO(jpeg)) as image:
            mask = supported_foreground(np.asarray(image.convert("RGB")))
        blobs = list(components(mask))
        squares = [p for p, fill in blobs if fill >= .93]
        if len(squares) != 1:
            return None, None
        discs = [p for p, fill in blobs if .52 < fill < .91]
        self.player = squares[0]
        self.goal = discs[0] if len(discs) == 1 else None
        return self.player, self.goal


class E10(Adaptive):
    """Create one instance per episode. Only step(jpeg, tick) is required."""

    def __init__(self):
        super().__init__("E08")
        self.vision = WallTracker()
