from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConformalThresholdResult:
    """Calibrated Conformal Risk Control threshold and empirical audit metrics."""

    alpha: float
    delta: float
    mode: str
    threshold: float
    calibration_risk: float
    calibration_coverage: float


class SplitConformalRiskController:
    """Distribution-free Conformal Risk Control (Angelopoulos et al., ICLR 2024) & RCPS."""

    def __init__(self, mode: str = "unconditional_hallucination", delta: float = 0.1):
        if mode not in ("unconditional_hallucination", "selective_error_rcps"):
            raise ValueError(f"Unsupported CRC mode: {mode}")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must be in (0, 1)")
        self.mode = mode
        self.delta = delta

    def calibrate(
        self,
        scores: np.ndarray,
        losses: np.ndarray,
        alpha: float = 0.05,
        min_selected: int = 10,
        n_grid: int = 201,
    ) -> ConformalThresholdResult:
        """Select smallest threshold lambda controlling finite-sample risk <= alpha."""
        s = np.asarray(scores, dtype=np.float64)
        l_arr = np.asarray(losses, dtype=np.float64)
        if len(s) != len(l_arr) or len(s) == 0:
            raise ValueError("scores and losses must have equal non-zero length")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")

        grid = np.linspace(0.0, 1.0, n_grid)
        n = len(s)

        if self.mode == "unconditional_hallucination":
            # CRC bound: E[L(lambda)] <= (sum(l_i * I[s_i >= lambda]) + 1) / (n + 1) <= alpha
            upper_bounds = np.empty_like(grid)
            coverages = np.empty_like(grid)
            for idx, lam in enumerate(grid):
                accepted = s >= lam
                upper_bounds[idx] = (float(np.sum(l_arr[accepted])) + 1.0) / float(n + 1)
                coverages[idx] = float(np.mean(accepted))

            # Enforce monotonicity from the right (Angelopoulos et al., Algorithm 1)
            chosen_idx = len(grid) - 1
            for idx in range(len(grid) - 1, -1, -1):
                if upper_bounds[idx] <= alpha:
                    chosen_idx = idx
                else:
                    break
            # If the last valid point violates strictly, step back down while upper_bounds <= alpha
            valid = np.where(upper_bounds <= alpha)[0]
            if len(valid) > 0:
                # Find smallest index such that ALL >= idx have bound <= alpha
                chosen_idx = len(grid) - 1
                while chosen_idx > 0 and upper_bounds[chosen_idx - 1] <= alpha:
                    chosen_idx -= 1
            return ConformalThresholdResult(
                alpha=alpha,
                delta=self.delta,
                mode=self.mode,
                threshold=float(grid[chosen_idx]),
                calibration_risk=float(upper_bounds[chosen_idx]),
                calibration_coverage=float(coverages[chosen_idx]),
            )

        # Conditional selective error upper confidence bound (Geifman & El-Yaniv / RCPS Hoeffding)
        chosen_threshold = 1.0
        chosen_risk = 0.0
        chosen_cov = 0.0
        for lam in grid:
            accepted = s >= lam
            m = int(np.sum(accepted))
            if m < min_selected:
                continue
            emp_risk = float(np.mean(l_arr[accepted]))
            hoeffding_margin = float(np.sqrt(np.log(1.0 / self.delta) / (2.0 * m)))
            ucb = emp_risk + hoeffding_margin
            if ucb <= alpha:
                chosen_threshold = float(lam)
                chosen_risk = ucb
                chosen_cov = float(m / n)
                break

        return ConformalThresholdResult(
            alpha=alpha,
            delta=self.delta,
            mode=self.mode,
            threshold=chosen_threshold,
            calibration_risk=chosen_risk,
            calibration_coverage=chosen_cov,
        )


def evaluate_conformal_threshold(
    scores: np.ndarray,
    is_valid_answer: np.ndarray,
    is_answerable: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Evaluate empirical risk, coverage, precision, and unsupported leak rate at threshold."""
    s = np.asarray(scores, dtype=np.float64)
    valid = np.asarray(is_valid_answer, dtype=bool)
    ans_mask = np.asarray(is_answerable, dtype=bool)

    accepted = s >= threshold
    n_total = len(s)
    n_acc = int(np.sum(accepted))

    coverage = float(n_acc / n_total) if n_total else 0.0
    valid_precision = float(np.mean(valid[accepted])) if n_acc else 1.0
    conditional_error = 1.0 - valid_precision if n_acc else 0.0
    uncond_hallucination_rate = float(np.mean(accepted & (~ans_mask))) if n_total else 0.0
    accepted_unans_fraction = float(np.mean(~ans_mask[accepted])) if n_acc else 0.0
    total_unans_leak_rate = (
        float(np.sum(accepted & (~ans_mask)) / np.sum(~ans_mask))
        if np.sum(~ans_mask)
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "accepted_count": float(n_acc),
        "coverage": coverage,
        "valid_precision": valid_precision,
        "conditional_error": conditional_error,
        "uncond_hallucination_rate": uncond_hallucination_rate,
        "accepted_unans_fraction": accepted_unans_fraction,
        "total_unans_leak_rate": total_unans_leak_rate,
    }



def estimate_covariate_shift_weights(
    source_features: np.ndarray,
    target_features: np.ndarray,
    max_weight: float = 5.0,
    min_weight: float = 0.2,
    c: float = 0.25,
) -> np.ndarray:
    """Estimate unlabeled density-ratio importance weights w(x) = p_tgt(x) / p_src(x)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    xs = np.asarray(source_features, dtype=np.float64)
    xt = np.asarray(target_features, dtype=np.float64)
    if xs.ndim != 2 or xt.ndim != 2 or xs.shape[1] != xt.shape[1]:
        raise ValueError("source_features and target_features must be 2D arrays with equal columns")

    scaler = StandardScaler()
    x_all = scaler.fit_transform(np.vstack([xs, xt]))
    y_dom = np.concatenate([np.zeros(len(xs), dtype=np.int64), np.ones(len(xt), dtype=np.int64)])
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(x_all, y_dom)

    probs = np.clip(clf.predict_proba(x_all[: len(xs)])[:, 1], 1e-3, 1.0 - 1e-3)
    raw_weights = probs / (1.0 - probs)
    clipped = np.clip(raw_weights, min_weight, max_weight)
    return clipped / max(float(np.mean(clipped)), 1e-8)


class WeightedConformalRiskController:
    """Covariate-shift weighted Split Conformal Risk Control (Tibshirani et al. 2019 + Angelopoulos et al. 2024)."""

    def __init__(self, max_weight: float = 5.0, min_weight: float = 0.2):
        self.max_weight = max_weight
        self.min_weight = min_weight

    def calibrate_under_shift(
        self,
        cal_scores: np.ndarray,
        cal_losses: np.ndarray,
        cal_features: np.ndarray,
        target_features: np.ndarray,
        alpha: float = 0.05,
        n_grid: int = 201,
    ) -> ConformalThresholdResult:
        """Select smallest threshold controlling weighted expected risk <= alpha on target shift."""
        s = np.asarray(cal_scores, dtype=np.float64)
        l_arr = np.asarray(cal_losses, dtype=np.float64)
        if len(s) != len(l_arr) or len(s) != len(cal_features) or len(s) == 0:
            raise ValueError("cal_scores, cal_losses, and cal_features must align cleanly")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")

        weights = estimate_covariate_shift_weights(
            cal_features, target_features, max_weight=self.max_weight, min_weight=self.min_weight
        )
        w_sum = float(np.sum(weights))
        w_top = float(np.max(weights))

        grid = np.linspace(0.0, 1.0, n_grid)
        upper_bounds = np.empty_like(grid)
        coverages = np.empty_like(grid)
        for idx, lam in enumerate(grid):
            accepted = s >= lam
            weighted_loss = float(np.sum(weights[accepted] * l_arr[accepted]))
            upper_bounds[idx] = (weighted_loss + w_top) / (w_sum + w_top)
            coverages[idx] = float(np.sum(weights[accepted]) / w_sum)

        chosen_idx = len(grid) - 1
        valid = np.where(upper_bounds <= alpha)[0]
        if len(valid) > 0:
            while chosen_idx > 0 and upper_bounds[chosen_idx - 1] <= alpha:
                chosen_idx -= 1

        return ConformalThresholdResult(
            alpha=alpha,
            delta=0.0,
            mode="weighted_covariate_shift",
            threshold=float(grid[chosen_idx]),
            calibration_risk=float(upper_bounds[chosen_idx]),
            calibration_coverage=float(coverages[chosen_idx]),
        )
