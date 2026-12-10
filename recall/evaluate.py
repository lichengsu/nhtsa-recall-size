"""Metrics for recall-size predictions on the log10 scale."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

LARGE = 100_000  # a "large" recall: 100k+ vehicles
LOG2 = np.log10(2)


def regression_metrics(y, pred):
    """Summarize errors in log10(vehicles).

    Args:
        y (array-like): True log10 units.
        pred (array-like): Predicted log10 units.

    Returns:
        dict: MAE and median absolute error in log10 units, the typical
        multiplicative error (10**median error), share within 2x and within
        10x of the truth, and Spearman rank correlation.
    """
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = np.abs(pred - y)
    return {
        "mae_log10": float(err.mean()),
        "median_ae_log10": float(np.median(err)),
        "typical_factor": float(10 ** np.median(err)),
        "within_2x": float((err <= LOG2).mean()),
        "within_10x": float((err <= 1).mean()),
        "spearman": (float(spearmanr(y, pred).statistic) if np.ptp(pred) > 0
                     else float("nan")),
    }


def classification_metrics(is_large, score, flag_share=0.10):
    """Summarize how well a score ranks large (100k+) recalls.

    Args:
        is_large (array-like): 1 if the recall covers 100k+ vehicles.
        score (array-like): Higher means more likely large.
        flag_share (float): Share of recalls an analyst would flag for
            capacity planning (top of the ranking).

    Returns:
        dict: PR-AUC (average precision), ROC-AUC, base rate, and precision
        and recall when the top ``flag_share`` of recalls are flagged.
    """
    is_large, score = np.asarray(is_large, int), np.asarray(score, float)
    k = max(1, int(round(flag_share * len(score))))
    top = np.argsort(-score, kind="stable")[:k]
    hits = is_large[top].sum()
    return {
        "pr_auc": float(average_precision_score(is_large, score)),
        "roc_auc": float(roc_auc_score(is_large, score)),
        "base_rate": float(is_large.mean()),
        "precision_at_top": float(hits / k),
        "recall_at_top": float(hits / max(1, is_large.sum())),
    }


def bootstrap_mae_diff(y, pred_a, pred_b, n=2000, seed=561):
    """Bootstrap CI for MAE(a) - MAE(b) on the same recalls.

    Args:
        y (array-like): True log10 units.
        pred_a (array-like): Predictions of model A.
        pred_b (array-like): Predictions of model B.
        n (int): Bootstrap resamples.
        seed (int): Random seed.

    Returns:
        dict: Point difference, 95% CI bounds, and share of resamples where
        A is not better than B (a one-sided bootstrap p-value).
    """
    y = np.asarray(y, float)
    da = np.abs(np.asarray(pred_a, float) - y)
    db = np.abs(np.asarray(pred_b, float) - y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    diffs = da[idx].mean(axis=1) - db[idx].mean(axis=1)
    return {
        "diff": float(da.mean() - db.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_not_better": float((diffs >= 0).mean()),
    }


def bootstrap_metric_ci(y, pred, fn, n=1000, seed=561):
    """Bootstrap 95% CI for any metric function of (y, pred).

    Args:
        y (array-like): Truth.
        pred (array-like): Predictions or scores.
        fn (callable): ``fn(y, pred) -> float``.
        n (int): Bootstrap resamples.
        seed (int): Random seed.

    Returns:
        tuple[float, float]: 2.5th and 97.5th percentiles.
    """
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2 and y.dtype.kind in "iub":
            continue
        vals.append(fn(y[i], pred[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
