import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from trustdoc.evaluation import (
    FUNSD_LABELS,
    aggregate_seed_metrics,
    compute_classification_metrics,
    compute_reliability_summary,
    risk_at_target_coverage,
)
from trustdoc.models.classical.baselines import (
    build_logistic_regression,
    build_random_forest,
)
from trustdoc.models.numpy_nn.mlp import NumpyMLP
from trustdoc.models.torch_nn.conversion import load_numpy_parameters
from trustdoc.models.torch_nn.losses import balanced_class_weights
from trustdoc.models.torch_nn.mlp import TorchMLP
from trustdoc.models.torch_nn.trainer import train as train_torch

CONFIG = Path("configs/experiments/multiseed_baselines.yaml")


def evaluate_probabilities(
    y_val: np.ndarray,
    probabilities: np.ndarray,
    runtime: float,
    eval_cfg: dict[str, Any],
) -> dict[str, float]:
    cls_metrics, _, _ = compute_classification_metrics(
        y_val,
        probabilities,
        labels=FUNSD_LABELS,
    )
    rel_metrics, _, risk_coverage = compute_reliability_summary(
        y_val,
        probabilities,
        n_bins=eval_cfg["calibration_bins"],
        high_conf_threshold=eval_cfg["high_conf_threshold"],
    )

    record: dict[str, float] = {
        "accuracy": cls_metrics.accuracy,
        "macro_f1": cls_metrics.macro_f1,
        "macro_precision": cls_metrics.macro_precision,
        "macro_recall": cls_metrics.macro_recall,
        "weighted_f1": cls_metrics.weighted_f1,
        "ece_10_bins": rel_metrics.ece_10_bins,
        "multiclass_brier_score": rel_metrics.multiclass_brier_score,
        "nll": rel_metrics.nll,
        "aurc": rel_metrics.aurc,
        "high_confidence_errors": float(rel_metrics.high_confidence_errors),
        "runtime_seconds": runtime,
    }

    for cov in eval_cfg.get("target_coverages", []):
        risk = risk_at_target_coverage(risk_coverage, cov)
        if risk is not None:
            record[f"risk_at_cov_{int(cov * 100)}"] = risk

    return record


def run_torch_seed(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    device = torch.device(cfg["device"])

    xt = torch.from_numpy(x_train).float().to(device)
    yt = torch.from_numpy(y_train).long().to(device)
    xv = torch.from_numpy(x_val).float().to(device)
    yv = torch.from_numpy(y_val).long().to(device)

    class_weights = (
        balanced_class_weights(yt, cfg["output_dim"])
        if cfg["class_weighting"] == "balanced"
        else None
    )

    model = TorchMLP(
        input_dim=cfg["input_dim"],
        hidden_dim1=cfg["hidden_dim1"],
        hidden_dim2=cfg["hidden_dim2"],
        output_dim=cfg["output_dim"],
        seed=seed,
    )
    if cfg.get("initialization") == "numpy_transfer":
        numpy_model = NumpyMLP(
            input_dim=cfg["input_dim"],
            hidden_dim1=cfg["hidden_dim1"],
            hidden_dim2=cfg["hidden_dim2"],
            output_dim=cfg["output_dim"],
            seed=seed,
        )
        load_numpy_parameters(numpy_model, model)

    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["learning_rate"])

    start = perf_counter()
    train_torch(
        model,
        optimizer,
        xt,
        yt,
        xv,
        yv,
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        seed=seed,
        verbose=False,
        class_weights=class_weights,
    )
    runtime = perf_counter() - start
    probabilities = model.predict_proba(xv).cpu().numpy()
    return probabilities, runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed FUNSD baselines.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(config["dataset"]["path"])
    output = Path(config["output"]["directory"])
    output.mkdir(parents=True, exist_ok=True)

    with (
        np.load(root / "train_scaled.npz") as train_npz,
        np.load(root / "validation_scaled.npz") as val_npz,
    ):
        x_train, y_train = train_npz["X"], train_npz["y"]
        x_val, y_val = val_npz["X"], val_npz["y"]

    seeds: list[int] = list(config["seeds"])
    eval_cfg: dict[str, Any] = config["evaluation"]
    models_cfg: dict[str, Any] = config["models"]

    per_seed_rows: list[dict[str, Any]] = []
    aggregates: dict[str, dict[str, dict[str, float]]] = {}

    model_runners = ("logistic_regression", "random_forest", "torch_mlp", "torch_mlp_weighted")

    for model_name in model_runners:
        seed_records: list[dict[str, float]] = []
        cfg = models_cfg[model_name]

        for seed in seeds:
            if model_name == "logistic_regression":
                clf = build_logistic_regression(
                    seed=seed,
                    max_iter=cfg["max_iter"],
                    c=cfg["c"],
                )
                start = perf_counter()
                clf.fit(x_train, y_train)
                runtime = perf_counter() - start
                probs = clf.predict_proba(x_val)
            elif model_name == "random_forest":
                clf = build_random_forest(
                    seed=seed,
                    n_estimators=cfg["n_estimators"],
                    max_depth=cfg["max_depth"],
                )
                start = perf_counter()
                clf.fit(x_train, y_train)
                runtime = perf_counter() - start
                probs = clf.predict_proba(x_val)
            else:
                probs, runtime = run_torch_seed(
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                    cfg,
                    seed,
                )

            record = evaluate_probabilities(y_val, probs, runtime, eval_cfg)
            seed_records.append(record)
            per_seed_rows.append({"model": model_name, "seed": seed, **record})

        summary = aggregate_seed_metrics(seed_records)
        aggregates[model_name] = {k: v.model_dump() for k, v in summary.items()}

        print(
            f"{model_name:20s} | "
            f"Macro F1: {summary['macro_f1'].mean:.4f} ± {summary['macro_f1'].std:.4f} | "
            f"Acc: {summary['accuracy'].mean:.4f} ± {summary['accuracy'].std:.4f} | "
            f"ECE: {summary['ece_10_bins'].mean:.4f} ± {summary['ece_10_bins'].std:.4f} | "
            f"AURC: {summary['aurc'].mean:.4f} ± {summary['aurc'].std:.4f}"
        )

    pd.DataFrame(per_seed_rows).to_csv(output / "per_seed_metrics.csv", index=False)

    summary_rows = [
        {"model": model_name, "metric": metric, **stats}
        for model_name, metrics_map in aggregates.items()
        for metric, stats in metrics_map.items()
    ]
    pd.DataFrame(summary_rows).to_csv(output / "summary_metrics.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps({"experiment_id": config["experiment_id"], "seeds": seeds, "models": aggregates}, indent=2),
        encoding="utf-8",
    )

    print(f"\nMulti-seed baseline results saved to {output}")


if __name__ == "__main__":
    main()
