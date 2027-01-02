from trustdoc.evaluation.calibration import (
    compute_ece,
    compute_multiclass_brier,
    compute_nll,
    validate_prediction_inputs,
)
from trustdoc.evaluation.classification import (
    FUNSD_LABELS,
    build_prediction_frame,
    compute_classification_metrics,
)
from trustdoc.evaluation.multiseed import aggregate_seed_metrics
from trustdoc.evaluation.plots import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_per_class_f1,
    plot_reliability_diagram,
    plot_risk_coverage_curve,
)
from trustdoc.evaluation.reporting import (
    save_classification_artifacts,
    save_reliability_artifacts,
)
from trustdoc.evaluation.selective import (
    compute_aurc,
    compute_reliability_summary,
    compute_risk_coverage,
    risk_at_target_coverage,
)
from trustdoc.evaluation.statistics import (
    mcnemar_test,
    paired_bootstrap_ci,
)

__all__ = [
    "FUNSD_LABELS",
    "aggregate_seed_metrics",
    "build_prediction_frame",
    "compute_aurc",
    "compute_classification_metrics",
    "compute_ece",
    "compute_multiclass_brier",
    "compute_nll",
    "compute_reliability_summary",
    "compute_risk_coverage",
    "mcnemar_test",
    "paired_bootstrap_ci",
    "plot_confusion_matrix",
    "plot_learning_curves",
    "plot_per_class_f1",
    "plot_reliability_diagram",
    "plot_risk_coverage_curve",
    "risk_at_target_coverage",
    "save_classification_artifacts",
    "save_reliability_artifacts",
    "validate_prediction_inputs",
]
