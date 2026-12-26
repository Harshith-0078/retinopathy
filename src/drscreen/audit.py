"""Data checks: unreadable images, exact copies, near-copies, images per grade."""
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .preprocess import prepare

FINGERPRINT = 32


def _fingerprint(img):
    """Small picture of the central retina with the smooth background removed.

    Using only the centre keeps the round camera border, which all images
    share, from making different eyes look alike.
    """
    s = img.width
    c = img.convert("L").crop((int(s * .15), int(s * .15), int(s * .85), int(s * .85)))
    c = c.resize((128, 128), Image.Resampling.BOX)
    detail = np.asarray(c, np.float32) - np.asarray(c.filter(ImageFilter.GaussianBlur(12)), np.float32)
    detail = detail.reshape(FINGERPRINT, 4, FINGERPRINT, 4).mean(axis=(1, 3)).ravel()
    detail -= detail.mean()
    norm = np.linalg.norm(detail)
    return detail / norm if norm > 1e-3 else np.zeros_like(detail)


def _process(row, cache_dir, size):
    image_id, path, source = row
    try:
        with Image.open(path) as im:
            raw = im.convert("RGB")
        img = prepare(raw, size)
    except Exception as e:  # noqa: BLE001 - any unreadable file is reported in the audit, never hidden
        return image_id, None, f"unreadable: {type(e).__name__}", None, None
    if img is None:
        return image_id, None, "almost black", None, None
    out = Path(cache_dir) / f"{source}_{image_id}.jpg"
    img.save(out, quality=95)
    return image_id, str(out), "", hashlib.md5(raw.tobytes()).hexdigest(), _fingerprint(img)


def near_duplicate_pairs(prints, threshold=0.95, chunk=2048):
    """All pairs (i, j), i < j, whose fingerprints correlate above `threshold`."""
    prints = np.asarray(prints, np.float32)
    left, right = [], []
    for start in range(0, len(prints), chunk):
        sims = prints[start:start + chunk] @ prints[start:].T
        i, j = np.nonzero(sims >= threshold)
        keep = i < j
        left.append(i[keep] + start)
        right.append(j[keep] + start)
    if not left:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(left), np.concatenate(right)


def audit(table, cache_dir, size, workers=4, threshold=0.95):
    """Check and cache every image.

    Returns (clean table, dropped table, near-duplicate pairs). The clean table
    has a `group` column: images in one group must stay in the same split.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    rows = list(table[["image_id", "path", "source"]].itertuples(index=False, name=None))
    job = partial(_process, cache_dir=str(cache_dir), size=size)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(job, rows, chunksize=16))
    else:
        results = [job(r) for r in rows]

    t = table.reset_index(drop=True).copy()
    t["cached"] = [r[1] for r in results]
    t["problem"] = [r[2] for r in results]
    t["md5"] = [r[3] for r in results]
    t["row"] = np.arange(len(t))

    # Exact copies: keep one. If the copies have different grades, no label can be trusted.
    ok = t["problem"] == ""
    by_hash = t[ok].groupby("md5")
    conflict = by_hash["grade"].transform("nunique") > 1
    extra = by_hash.cumcount() > 0
    # Patients linked by an exact copy must stay together, so remember the link before dropping.
    links = by_hash["patient_id"].agg(list)
    t.loc[extra[extra].index, "problem"] = "exact copy"
    t.loc[conflict[conflict].index, "problem"] = "exact copies with different grades"

    dropped = t[t["problem"] != ""].drop(columns=["row", "cached"]).reset_index(drop=True)
    clean = t[t["problem"] == ""].reset_index(drop=True)
    if clean.empty:
        raise ValueError("No usable images left after the checks")
    prints = np.stack([results[r][4] for r in clean["row"]])
    i, j = near_duplicate_pairs(prints, threshold)
    pairs = pd.DataFrame({
        "path_a": clean["cached"].to_numpy()[i], "path_b": clean["cached"].to_numpy()[j],
        "grade_a": clean["grade"].to_numpy()[i], "grade_b": clean["grade"].to_numpy()[j],
        "similarity": (prints[i] * prints[j]).sum(axis=1),
    })

    # Join images into groups: same patient, near-copy, or patients sharing an exact copy.
    patients = {p: k for k, p in enumerate(pd.unique(t["patient_id"]))}
    node = clean["patient_id"].map(patients).to_numpy()
    edges = [(node[a], node[b]) for a, b in zip(i, j)]
    for members in links:
        edges += [(patients[members[0]], patients[m]) for m in members[1:]]
    n = len(patients)
    if edges:
        a, b = np.array(edges).T
        _, component = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
    else:
        component = np.arange(n)
    clean["group"] = component[node]

    biggest = clean["group"].value_counts().iloc[0]
    if biggest > max(20, 0.02 * len(clean)):
        print(f"WARNING: one group holds {biggest} images. The near-copy threshold is probably too "
              "loose for this data: look at the pairs before training.")
    return clean.drop(columns=["row", "problem"]), dropped, pairs


def summarise(clean, dropped, pairs):
    print(f"Usable images: {len(clean)}   Dropped: {len(dropped)}   Near-copy pairs: {len(pairs)}")
    if len(dropped):
        print(dropped["problem"].value_counts().to_string())
    counts = clean["grade"].value_counts().reindex(range(5), fill_value=0)
    names = ["0 none", "1 mild", "2 moderate", "3 severe", "4 proliferative"]
    print("\nImages per grade:")
    for name, c in zip(names, counts):
        print(f"  {name:<16}{c:>7}  {c / len(clean):6.1%}")
