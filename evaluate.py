"""
src/evaluate.py
---------------
Evaluation utilities for BirdCLEF+ 2026.

The competition metric is macro-averaged ROC-AUC *skipping classes with no
true positive labels* in the evaluated split.  We replicate this exactly so
CV numbers are directly comparable to LB scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def macro_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    min_positives: int = 1,
) -> float:
    """
    Macro-averaged ROC-AUC, skipping classes with fewer than `min_positives`
    positive examples — matching the competition evaluation protocol.

    Parameters
    ----------
    y_true : uint8 ndarray, shape (n_samples, n_classes)
    y_score : float32 ndarray, shape (n_samples, n_classes)
    min_positives : int
        Classes with fewer positives are excluded from the average.

    Returns
    -------
    float : macro AUC over included classes.
    """
    n_classes  = y_true.shape[1]
    aucs       = []
    n_skipped  = 0

    for c in range(n_classes):
        pos = int(y_true[:, c].sum())
        if pos < min_positives:
            n_skipped += 1
            continue
        try:
            aucs.append(roc_auc_score(y_true[:, c], y_score[:, c]))
        except ValueError:
            n_skipped += 1

    if not aucs:
        return float("nan")
    return float(np.mean(aucs))


def per_class_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    primary_labels: list[str],
    *,
    min_positives: int = 1,
) -> pd.DataFrame:
    """
    Return a DataFrame with per-class AUC, sorted descending.
    Useful for diagnosing which species benefit from each ablation step.
    """
    rows = []
    for c, label in enumerate(primary_labels):
        pos = int(y_true[:, c].sum())
        if pos < min_positives:
            rows.append({"label": label, "n_pos": pos, "auc": float("nan")})
            continue
        try:
            auc = roc_auc_score(y_true[:, c], y_score[:, c])
        except ValueError:
            auc = float("nan")
        rows.append({"label": label, "n_pos": pos, "auc": auc})

    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def print_fold_summary(fold_aucs: list[float], label: str = "CV") -> None:
    """
    Pretty-print fold-level AUC results with mean ± std.
    Matches the format used in our ablation table.
    """
    arr  = np.array(fold_aucs)
    mean = arr.mean()
    std  = arr.std()
    print(f"\n{'─'*50}")
    print(f"  {label}")
    for i, auc in enumerate(fold_aucs):
        print(f"    Fold {i+1}: {auc:.5f}")
    print(f"  {'─'*30}")
    print(f"  Mean ± Std : {mean:.5f} ± {std:.5f}")
    print(f"{'─'*50}\n")


def append_cv_result(
    results_path: str,
    experiment: str,
    fold_aucs: list[float],
    notes: str = "",
) -> None:
    """
    Append a CV result row to results/cv_results.csv.
    Creates the file if it does not exist.
    This gives us an append-only experiment log — good for the paper.
    """
    import os
    arr  = np.array(fold_aucs)
    row  = {
        "experiment": experiment,
        "mean_auc"  : round(arr.mean(), 6),
        "std_auc"   : round(arr.std(),  6),
        "n_folds"   : len(fold_aucs),
        "fold_aucs" : str([round(a, 6) for a in fold_aucs]),
        "notes"     : notes,
    }
    df_new = pd.DataFrame([row])

    if os.path.exists(results_path):
        df_old = pd.read_csv(results_path)
        df_out = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_out = df_new

    df_out.to_csv(results_path, index=False)
    print(f"  → Logged to {results_path}")
