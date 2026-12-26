"""Find the labelled images on disk and put them in one common table.

Columns: image_id, path, grade (0-4), patient_id, source
"""
import os
from pathlib import Path

import pandas as pd

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# source name -> (label file, image column, grade column)
SOURCES = {
    "aptos": ("train.csv", "id_code", "diagnosis"),
    "eyepacs": ("trainLabels.csv", "image", "level"),
}


def _walk(root):
    for folder, _, files in os.walk(root, followlinks=True):
        for name in files:
            yield Path(folder) / name


def _patient_id(source, image_id):
    # EyePACS names are "<patient>_left" / "<patient>_right".
    # APTOS does not publish patient ids, so each image stands alone here and
    # the near-duplicate check in audit.py is the only protection available.
    patient = image_id.rsplit("_", 1)[0] if source == "eyepacs" else image_id
    return f"{source}:{patient}"


def find_dataset(root, source):
    """Return the image table for `source`, searching anywhere below `root`."""
    label_name, id_col, grade_col = SOURCES[source]
    files = sorted(_walk(root))

    label_file = None
    for f in files:
        if f.name == label_name and {id_col, grade_col} <= set(pd.read_csv(f, nrows=1).columns):
            label_file = f
            break
    if label_file is None:
        raise FileNotFoundError(
            f"No {label_name} with columns {id_col},{grade_col} below {root}. "
            f"Is the {source} dataset attached to this notebook?"
        )

    labels = pd.read_csv(label_file, dtype={id_col: str})
    images = {}
    # Some uploads hold a second, cropped copy of every image: prefer the plain one.
    for f in sorted(files, key=lambda p: ("cropped" in str(p).lower(), str(p))):
        if f.suffix.lower() in IMAGE_SUFFIXES and label_file.parent in f.parents:
            images.setdefault(f.stem, str(f))

    table = pd.DataFrame({
        "image_id": labels[id_col],
        "path": labels[id_col].map(images),
        "grade": labels[grade_col],
        "patient_id": [_patient_id(source, i) for i in labels[id_col]],
        "source": source,
    })
    missing = int(table["path"].isna().sum())
    if missing == len(table):
        raise FileNotFoundError(f"Found {label_file}, but none of its images next to it.")
    if missing:
        print(f"WARNING: {missing} of {len(table)} labelled images are missing and were skipped.")
    table = table.dropna(subset=["path"]).reset_index(drop=True)

    if not table["grade"].isin(range(5)).all():
        raise ValueError(f"{label_file} contains grades outside 0-4")
    if table["image_id"].duplicated().any():
        raise ValueError(f"{label_file} lists the same image more than once")
    table["grade"] = table["grade"].astype(int)
    return table
