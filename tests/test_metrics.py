import numpy as np
import pytest

from drscreen.metrics import pick_threshold, scores, scores_with_ci


def onehot(grades):
    return np.eye(5)[grades]


def test_perfect_and_always_healthy():
    g = np.array([0] * 80 + [1, 2, 3, 4] * 5)
    assert scores(g, onehot(g), 0.5)["kappa"] == pytest.approx(1)
    lazy = scores(g, onehot(np.zeros_like(g)), 0.5)  # 80% accurate, but useless
    assert lazy["kappa"] == 0 and lazy["sensitivity"] == 0 and lazy["specificity"] == 1


@pytest.mark.parametrize("target", [0.8, 0.9, 0.95, 1.0])
def test_threshold_reaches_target(target):
    rng = np.random.default_rng(0)
    g = rng.integers(0, 5, 400)
    p = rng.dirichlet(np.ones(5), 400) + 0.3 * onehot(g)
    p /= p.sum(1, keepdims=True)
    t = pick_threshold(g, p, target)
    assert scores(g, p, t)["sensitivity"] >= target
    assert scores(g, p, t + 1e-6)["sensitivity"] < target + 1 / (g >= 2).sum()


def test_interval_contains_value_and_widens_with_grouping():
    rng = np.random.default_rng(1)
    g = np.repeat(rng.integers(0, 5, 100), 4)
    noisy = np.repeat(rng.random(100) < 0.3, 4)
    p = onehot(np.where(noisy, (g + 2) % 5, g))
    by_patient = scores_with_ci(g, p, np.repeat(np.arange(100), 4), 0.5, rounds=300)["kappa"]
    by_image = scores_with_ci(g, p, np.arange(400), 0.5, rounds=300)["kappa"]
    assert by_patient["low"] < by_patient["value"] < by_patient["high"]
    assert by_patient["high"] - by_patient["low"] > by_image["high"] - by_image["low"]
