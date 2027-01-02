from collections.abc import Callable

import numpy as np
from scipy.stats import binom


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap difference (B - A), CI bounds, and two-sided p-value."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("values_a and values_b must have equal non-zero length")

    rng = np.random.default_rng(seed)
    n = len(a)
    obs_a = float(stat_fn(a))
    obs_b = float(stat_fn(b))
    obs_diff = obs_b - obs_a

    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(stat_fn(b[idx])) - float(stat_fn(a[idx]))

    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(diffs, alpha / 2.0))
    ci_high = float(np.quantile(diffs, 1.0 - alpha / 2.0))

    # Two-sided paired bootstrap test
    p_left = float(np.mean(diffs <= 0.0))
    p_right = float(np.mean(diffs >= 0.0))
    p_value = float(min(1.0, 2.0 * min(p_left, p_right)))

    return {
        "mean_a": obs_a,
        "mean_b": obs_b,
        "diff_b_minus_a": obs_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
    }


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Run exact binomial two-sided McNemar test on paired correctness outcomes."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("correct_a and correct_b must have equal non-zero length")

    b_only = int(np.sum((~a) & b))  # A wrong, B right
    a_only = int(np.sum(a & (~b)))  # A right, B wrong
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"a_only": 0.0, "b_only": 0.0, "chi2_cc": 0.0, "p_value": 1.0}

    chi2_cc = float(((abs(a_only - b_only) - 1.0) ** 2) / n_disc) if n_disc > 0 else 0.0
    p_value = float(binom.cdf(min(a_only, b_only), n_disc, 0.5) * 2.0)
    return {
        "a_only": float(a_only),
        "b_only": float(b_only),
        "chi2_cc": chi2_cc,
        "p_value": min(1.0, p_value),
    }
