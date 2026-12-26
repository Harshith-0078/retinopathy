import json
from pathlib import Path

import pytest
import timm
import torch
from fake_data import make_eyepacs

from drscreen.audit import audit
from drscreen.config import Config
from drscreen.data import find_dataset
from drscreen.splits import make_split
from drscreen.train import colour_scaling, evaluate, restore, train


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    d = tmp_path_factory.mktemp("eyes")
    make_eyepacs(d)
    return make_split(audit(find_dataset(d, "eyepacs"), d / "cache", 128)[0])


def cfg(**kw):
    base = {"name": "t", "model": "mobilenetv3_small_050", "pretrained": False, "image_size": 96,
            "batch_size": 16, "epochs": 3, "lr": 1e-3, "workers": 2, "patience": 99}
    return Config(**{**base, **kw})


def test_resumed_run_equals_uninterrupted_run(table, tmp_path):
    whole = train(cfg(), table, tmp_path / "a")
    train(cfg(), table, tmp_path / "b", stop_after_epochs=1)
    resumed = train(cfg(), table, tmp_path / "b")
    assert len(whole) == len(resumed) == 3
    a, b = (torch.load(tmp_path / x / "last.pt", weights_only=True)["model"] for x in "ab")
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-5) for k in a)


def test_refuses_wrong_checkpoint(table, tmp_path):
    train(cfg(epochs=1), table, tmp_path)
    with pytest.raises(ValueError, match="different settings"):
        train(cfg(epochs=1, lr=1e-2), table, tmp_path)
    other = make_split(table.drop(columns="split"), seed=7)
    with pytest.raises(ValueError, match="different split"):
        train(cfg(epochs=1), other, tmp_path)
    with pytest.raises(ValueError, match="different split"):
        evaluate(cfg(epochs=1), other, tmp_path)


def test_time_limit_stops_before_starting(table, tmp_path):
    assert len(train(cfg(max_hours=0), table, tmp_path)) == 0


def test_model_learns_and_report_is_written(table, tmp_path):
    c = cfg(epochs=25, lr=3e-3)
    history = train(c, table, tmp_path)
    assert history["train_loss"].iloc[-1] < 0.7 * history["train_loss"].iloc[0]
    report, pred = evaluate(c, table, tmp_path, "test")
    assert report["scores"]["auc"]["value"] > 0.85
    assert len(pred) == report["images"] == (table["split"] == "test").sum()
    assert json.loads((tmp_path / "report_test.json").read_text())["split"] == "test"


def test_colour_scaling_follows_the_model():
    assert colour_scaling("tf_efficientnet_lite2") != colour_scaling("mobilenetv3_large_100")


def test_restore_picks_the_furthest_progress(table, tmp_path):
    for version, epochs in (("v1", 2), ("v2", 1)):
        train(cfg(), table, tmp_path / "input" / version / "runs" / "t", stop_after_epochs=epochs)
    out = tmp_path / "working" / "runs" / "t"
    assert restore(tmp_path / "input", out)
    assert len(train(cfg(), table, out)) == 3
    assert not restore(tmp_path / "input", tmp_path / "working" / "runs" / "another")


@pytest.mark.parametrize("name", ["baseline", "main"])
def test_shipped_configs_build(name):
    c = Config.load(Path(__file__).parents[1] / "configs" / f"{name}.yaml")
    net = timm.create_model(c.model, pretrained=False, num_classes=5).eval()
    with torch.no_grad():
        assert net(torch.zeros(1, 3, c.image_size, c.image_size)).shape == (1, 5)
