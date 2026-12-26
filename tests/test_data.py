import numpy as np
import pandas as pd
import pytest
from fake_data import fake_eye, make_aptos, make_eyepacs
from PIL import Image

from drscreen.audit import audit
from drscreen.data import find_dataset
from drscreen.preprocess import prepare
from drscreen.splits import check_split, make_split, split_fingerprint


def test_finds_eyepacs_and_prefers_uncropped_images(tmp_path):
    make_eyepacs(tmp_path, patients=5)
    t = find_dataset(tmp_path, "eyepacs")
    assert len(t) == 10
    assert not t["path"].str.contains("cropped").any()
    assert t["patient_id"].nunique() == 5


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="attached"):
        find_dataset(tmp_path, "aptos")


def test_prepare_removes_border_and_keeps_round_shape():
    img = fake_eye(np.random.default_rng(0), 0, width=600, height=300)
    out = np.asarray(prepare(img, 200))
    assert out.shape == (200, 200, 3)
    # the retina now touches all four sides
    assert min(out[3, 100].max(), out[-4, 100].max(), out[100, 3].max(), out[100, -4].max()) > 60
    assert out[0, 0].max() < 20


def test_prepare_rejects_black_image():
    assert prepare(Image.new("RGB", (300, 300)), 100) is None


@pytest.fixture
def messy(tmp_path):
    """APTOS-like data with planted problems."""
    root = make_aptos(tmp_path / "in", images=150)
    img = root / "train_images"
    labels = pd.read_csv(root / "train.csv")
    base = Image.open(img / "a0003.png")
    # near-copy: other resolution and brightness, saved as a lossy file and back
    base.resize((720, 520)).point(lambda v: min(255, int(v * 1.08))).save(tmp_path / "x.jpg", quality=70)
    Image.open(tmp_path / "x.jpg").save(img / "near.png")
    Image.open(img / "a0010.png").save(img / "copy.png")
    Image.open(img / "a0011.png").save(img / "conflict.png")
    Image.new("RGB", (300, 300)).save(img / "black.png")
    (img / "broken.png").write_bytes(b"not an image")
    extra = pd.DataFrame({"id_code": ["near", "copy", "conflict", "black", "broken"], "diagnosis": [3, 0, 4, 0, 0]})
    pd.concat([labels, extra]).to_csv(root / "train.csv", index=False)
    return find_dataset(root, "aptos"), tmp_path / "cache"


def test_audit_catches_every_planted_problem(messy):
    table, cache = messy
    clean, dropped, pairs = audit(table, cache, 256, workers=2)
    why = dropped.set_index("image_id")["problem"]
    assert why["black"] == "almost black"
    assert why["broken"].startswith("unreadable")
    assert (why == "exact copy").sum() == 1
    assert set(why[why == "exact copies with different grades"].index) == {"a0011", "conflict"}
    group = clean.set_index("image_id")["group"]
    assert group["near"] == group["a0003"]
    assert len(pairs) == 1, "different eyes must not be called copies"
    assert len(clean) + len(dropped) == len(table)


def test_split_keeps_patients_and_copies_together(messy, tmp_path):
    table, cache = messy
    eyes = tmp_path / "eyes"
    make_eyepacs(eyes)
    both = pd.concat([table, find_dataset(eyes, "eyepacs")], ignore_index=True)
    clean, _, _ = audit(both, cache, 256)
    s = make_split(clean)
    assert (s.groupby("patient_id")["split"].nunique() == 1).all()
    by_id = s.set_index("image_id")["split"]
    assert by_id["near"] == by_id["a0003"]
    share = s["split"].value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.8 and share["val"] > 0.1 and share["test"] > 0.1
    # same answer whatever order the files were found in
    assert split_fingerprint(make_split(clean.sample(frac=1, random_state=3))) == split_fingerprint(s)


def test_check_split_detects_a_leak():
    t = pd.DataFrame({"group": range(15), "patient_id": range(15), "grade": list(range(5)) * 3,
                      "split": ["train"] * 5 + ["val"] * 5 + ["test"] * 5})
    check_split(t)
    t.loc[14, "patient_id"] = 0
    with pytest.raises(AssertionError, match="Leakage"):
        check_split(t)
