"""Made-up retina-like pictures, so the code can be tested without medical data."""
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def fake_eye(rng, grade, width=360, height=260):
    img = Image.new("RGB", (width, height))
    d = ImageDraw.Draw(img)
    cx, cy, r = width // 2, height // 2, height // 2 - 8
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(190, 90, 40))
    for _ in range(12):  # vessels: different for every eye
        a, b = rng.uniform(0, 2 * np.pi, 2)
        d.line([cx + r * .9 * np.cos(a), cy + r * .9 * np.sin(a), cx + r * .9 * np.cos(b), cy + r * .9 * np.sin(b)],
               fill=(120, 30, 20), width=3)
    for _ in range(grade * 8):  # "lesions": more with a higher grade
        a, q = rng.uniform(0, 2 * np.pi), rng.uniform(0, r * .8)
        x, y = cx + q * np.cos(a), cy + q * np.sin(a)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 240, 120))
    return img


def make_eyepacs(root, patients=100, seed=0):
    """EyePACS layout, including the nested folder and a cropped duplicate folder."""
    rng = np.random.default_rng(seed)
    base = root / "some" / "mount" / "path"
    for d in ("resized_train/resized_train", "resized_train_cropped/resized_train_cropped"):
        (base / d).mkdir(parents=True)
    rows = []
    for p in range(patients):
        for side in ("left", "right"):
            grade = p % 5
            name = f"{p + 10}_{side}"
            img = fake_eye(rng, grade)
            img.save(base / "resized_train/resized_train" / f"{name}.jpeg", quality=92)
            img.save(base / "resized_train_cropped/resized_train_cropped" / f"{name}.jpeg", quality=92)
            rows.append((name, grade))
    pd.DataFrame(rows, columns=["image", "level"]).to_csv(base / "trainLabels.csv", index=False)
    return base


def make_aptos(root, images=150, seed=1):
    rng = np.random.default_rng(seed)
    (root / "train_images").mkdir(parents=True)
    rows = []
    for i in range(images):
        fake_eye(rng, i % 5).save(root / "train_images" / f"a{i:04d}.png")
        rows.append((f"a{i:04d}", i % 5))
    pd.DataFrame(rows, columns=["id_code", "diagnosis"]).to_csv(root / "train.csv", index=False)
    return root
