from collections.abc import Mapping, Sequence

import numpy as np

from trustdoc.schemas.evaluation import SeedAggregate


def aggregate_seed_metrics(
    records: Sequence[Mapping[str, float]],
) -> dict[str, SeedAggregate]:
    """Compute mean, std, min, and max across multiple seed runs."""
    if not records:
        raise ValueError("At least one seed record is required")

    keys = tuple(records[0].keys())
    summary: dict[str, SeedAggregate] = {}

    for key in keys:
        values = np.asarray([float(record[key]) for record in records], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values encountered for metric '{key}'")

        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[key] = SeedAggregate(
            n=len(values),
            mean=float(np.mean(values)),
            std=std,
            min=float(np.min(values)),
            max=float(np.max(values)),
        )

    return summary
