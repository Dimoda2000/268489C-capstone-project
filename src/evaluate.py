"""Metrics, uncertainty (country-cluster bootstrap), significance tests and plots."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from statsmodels.stats.contingency_tables import mcnemar

from . import config as C


def metrics(y, prob, thr=0.5, pred=None, is_probability=True) -> dict:
    """prob may be a ranking score (e.g. the trend rule); then Brier is not defined."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(prob) >= thr).astype(int) if pred is None else np.asarray(pred).astype(int)
    out = {
        "n": len(y), "pos_rate": y.mean(),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificity": recall_score(1 - y, 1 - pred, zero_division=0),
    }
    if prob is not None and len(np.unique(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, prob)
        out["pr_auc"] = average_precision_score(y, prob)
        out["brier"] = brier_score_loss(y, np.clip(prob, 0, 1)) if is_probability else np.nan
    else:
        out.update(roc_auc=np.nan, pr_auc=np.nan, brier=np.nan)
    return out


def best_threshold(y, prob, grid=np.linspace(0.05, 0.95, 91), tol=0.005) -> float:
    """Threshold maximising F1 for the HIGH RISK class (chosen on validation data only).
    The F1 curve is usually flat near its optimum, so among thresholds within `tol` of the
    best F1 the one closest to 0.5 is taken - this avoids fragile extreme thresholds."""
    scores = np.array([f1_score(y, (prob >= t).astype(int), zero_division=0) for t in grid])
    near = grid[scores >= scores.max() - tol]
    return float(near[np.argmin(np.abs(near - 0.5))])


def cluster_bootstrap_ci(y, pred_a, pred_b, groups, metric=f1_score, n_boot=2000, seed=C.SEED):
    """95% CI for metric(a) - metric(b), resampling countries (observations within a
    country are correlated across origin years, so rows are not independent)."""
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b, groups = map(np.asarray, (y, pred_a, pred_b, groups))
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    deltas = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_g[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(metric(y[idx], pred_a[idx]) - metric(y[idx], pred_b[idx]))
    d = np.array(deltas)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def mcnemar_test(y, pred_a, pred_b) -> dict:
    y, a, b = map(lambda x: np.asarray(x).astype(int), (y, pred_a, pred_b))
    ca, cb = a == y, b == y
    table = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
    res = mcnemar(table, exact=True)
    return {"a_right_b_wrong": int(table[0][1]), "a_wrong_b_right": int(table[1][0]),
            "p_value": float(res.pvalue)}


# ---------------------------------------------------------------- plots
def plot_curves(y, probs: dict, title: str, fname: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, label=f"{name} (AP={average_precision_score(y, p):.3f})")
        if "score" not in name:  # rule scores are rankings, not probabilities
            frac, mean = calibration_curve(y, np.clip(p, 0, 1), n_bins=10, strategy="quantile")
            axes[2].plot(mean, frac, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-Recall", xlabel="Recall", ylabel="Precision")
    axes[2].set(title="Calibration", xlabel="Mean predicted probability", ylabel="Observed HIGH RISK rate")
    for a in axes:
        a.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / fname, dpi=130)
    plt.close(fig)


def plot_confusions(y, preds: dict, title: str, fname: str):
    fig, axes = plt.subplots(1, len(preds), figsize=(3.6 * len(preds), 3.4))
    for ax, (name, pred) in zip(np.atleast_1d(axes), preds.items()):
        cm = confusion_matrix(y, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["LOW", "HIGH"])
        ax.set_yticks([0, 1], ["LOW", "HIGH"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / fname, dpi=130)
    plt.close(fig)
