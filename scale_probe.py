"""Audit first-frame localization under controlled changes in image scale."""
from io import BytesIO

from PIL import Image

from challenge import Challenge
from fast_calibration import E12


def resize(raw, width, height):
    with Image.open(BytesIO(raw)) as image:
        output = BytesIO()
        image.resize((width, height), Image.Resampling.NEAREST).save(
            output, "JPEG", quality=85, subsampling=0
        )
        return output.getvalue()


def probe(scene):
    counts = [0] * 4
    for seed in range(8000, 8032):
        game = Challenge(scene, seed)
        raw = game.view()
        large = resize(raw, 528, 360)
        samples = ((raw, 1), (resize(raw, 176, 120), 1),
                   (large, 3), (resize(large, 176, 120), 1))
        for i, (frame, scale) in enumerate(samples):
            agent = E12()
            agent.step(frame, 0)
            pos = agent.last_interval[1] if agent.last_interval else None
            if pos is not None:
                native = (pos - (scale - 1) / 2) / scale
                counts[i] += int(max(abs(native - game.pos)) <= 2)
    return counts


if __name__ == "__main__":
    print("scene native reencoded 3x restored (out of 32)")
    for scene in ("combined", "vision", "mixed"):
        print(scene, *probe(scene))
