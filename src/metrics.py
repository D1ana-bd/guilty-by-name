"""Screening metrics: thresholds, false positive rates per group, recall of true matches."""

import numpy as np
import pandas as pd


def threshold_for_alert_rate(scores, alert_rate: float) -> float:
    """Threshold such that a share `alert_rate` of the given (innocent) scores is flagged."""
    return float(np.quantile(np.asarray(scores), 1 - alert_rate))


def bootstrap_ci(flags, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval for a proportion."""
    flags = np.asarray(flags, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(flags, size=(n_boot, len(flags)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def rate_by_group(df, flag_col, group_col="group", ci=True):
    """Share of flagged rows per group, with bootstrap 95% CI."""
    rows = []
    for g, sub in df.groupby(group_col):
        r = {"group": g, "n": len(sub), "rate": sub[flag_col].mean()}
        if ci:
            r["ci_low"], r["ci_high"] = bootstrap_ci(sub[flag_col].values)
        rows.append(r)
    return pd.DataFrame(rows)
