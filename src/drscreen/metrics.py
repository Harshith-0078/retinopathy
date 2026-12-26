"""Scores.

Accuracy is not a headline score: most images are healthy, so always answering
"healthy" would look good. Instead:
- quadratic kappa: agreement on the 0-4 grade, big mistakes cost more
- sensitivity / specificity for "refer to a doctor" (grade 2 or higher)
"""
import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, confusion_matrix, roc_auc_score

REFERABLE = 2


def referable_score(probs):
    return np.asarray(probs)[:, REFERABLE:].sum(axis=1)


def pick_threshold(grades, probs, target_sensitivity):
    """Highest threshold that still reaches the target sensitivity. Use validation data only."""
    sick = np.sort(referable_score(probs)[np.asarray(grades) >= REFERABLE])
    if len(sick) == 0:
        raise ValueError("No referable images to choose a threshold from")
    allowed_misses = int(np.floor((1 - target_sensitivity) * len(sick) + 1e-9))
    return float(sick[allowed_misses])


def scores(grades, probs, threshold):
    grades, probs = np.asarray(grades), np.asarray(probs)
    sick, score = grades >= REFERABLE, referable_score(probs)
    flagged = score >= threshold
    both = 0 < sick.sum() < len(sick)
    return {
        "kappa": float(cohen_kappa_score(grades, probs.argmax(1), weights="quadratic", labels=range(5))),
        "sensitivity": float(flagged[sick].mean()) if sick.any() else float("nan"),
        "specificity": float((~flagged[~sick]).mean()) if (~sick).any() else float("nan"),
        "auc": float(roc_auc_score(sick, score)) if both else float("nan"),
        "auc_pr": float(average_precision_score(sick, score)) if both else float("nan"),
    }


def scores_with_ci(grades, probs, groups, threshold, rounds=1000, seed=42):
    """Each score with a 95% interval, resampling whole patients rather than images."""
    grades, probs = np.asarray(grades), np.asarray(probs)
    _, code = np.unique(np.asarray(groups), return_inverse=True)
    members = np.split(np.argsort(code, kind="stable"), np.cumsum(np.bincount(code))[:-1])
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(rounds):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        samples.append(scores(grades[idx], probs[idx], threshold))
    out = {}
    for name, value in scores(grades, probs, threshold).items():
        low, high = np.nanpercentile([s[name] for s in samples], [2.5, 97.5])
        out[name] = {"value": value, "low": float(low), "high": float(high)}
    return out


def confusion(grades, probs):
    return confusion_matrix(grades, np.asarray(probs).argmax(1), labels=range(5))
