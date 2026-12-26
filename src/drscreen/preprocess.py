"""Turn any fundus photo into a square, border-free image.

The phone app must repeat exactly these steps, so keep them simple.
"""
import numpy as np
from PIL import Image


def crop_to_retina(img, threshold=12):
    """Cut away the black border. Returns None if almost nothing is visible."""
    small = img.copy()
    small.thumbnail((512, 512))
    bright = np.asarray(small).max(axis=2) > threshold
    # A row or column counts as retina when 2% of it is bright (ignores specks and text).
    rows = np.flatnonzero(bright.mean(axis=1) > 0.02)
    cols = np.flatnonzero(bright.mean(axis=0) > 0.02)
    if len(rows) == 0 or len(cols) == 0 or bright.mean() < 0.05:
        return None
    sx, sy = img.width / small.width, img.height / small.height
    return img.crop((int(cols[0] * sx), int(rows[0] * sy),
                     round((cols[-1] + 1) * sx), round((rows[-1] + 1) * sy)))


def pad_to_square(img):
    side = max(img.size)
    out = Image.new("RGB", (side, side))
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def prepare(img, size):
    """Full preprocessing. Returns None for an unusable (almost black) image."""
    img = crop_to_retina(img.convert("RGB"))
    if img is None:
        return None
    return pad_to_square(img).resize((size, size), Image.Resampling.BICUBIC, reducing_gap=3.0)
