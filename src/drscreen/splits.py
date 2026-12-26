"""Split into train / validation / test (70 / 15 / 15).

Leakage question: does training contain indirect information about a test image?
Answer: both eyes of a patient, and near-copies of an image, share a `group`,
and a group is never divided. `check_split` proves it on every run.
"""
import hashlib

from sklearn.model_selection import StratifiedGroupKFold

FOLDS = 20
TEST_FOLDS = {0, 1, 2}
VAL_FOLDS = {3, 4, 5}


def make_split(clean, seed=42):
    # Sort first, so the split does not depend on the order files were found in.
    t = clean.sort_values(["source", "image_id"]).reset_index(drop=True)
    t["split"] = "train"
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(folds.split(t, t["grade"], t["group"])):
        if k in TEST_FOLDS:
            t.loc[idx, "split"] = "test"
        elif k in VAL_FOLDS:
            t.loc[idx, "split"] = "val"
    check_split(t)
    return t


def check_split(t):
    """Raise if any patient or group appears in more than one split."""
    for col in ("group", "patient_id"):
        shared = t.groupby(col)["split"].nunique()
        if (shared > 1).any():
            raise AssertionError(f"Leakage: {(shared > 1).sum()} {col} values appear in several splits")
    for name in ("train", "val", "test"):
        present = set(t.loc[t["split"] == name, "grade"])
        if present != set(range(5)):
            raise AssertionError(f"Split '{name}' is missing grades {set(range(5)) - present}")


def split_fingerprint(t):
    """Short code that changes if any image, grade or split assignment changes."""
    rows = t.sort_values(["source", "image_id"])[["source", "image_id", "grade", "split"]]
    return hashlib.sha256(rows.to_csv(index=False).encode()).hexdigest()[:16]
