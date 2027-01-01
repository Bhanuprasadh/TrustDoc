import torch


def balanced_class_weights(
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Calculate inverse-frequency balanced weights."""

    if num_classes <= 0:
        raise ValueError("Invalid number of classes")

    if targets.ndim != 1 or targets.numel() == 0:
        raise ValueError("Invalid targets")

    if targets.dtype != torch.long:
        raise ValueError("Targets must use torch.long")

    if targets.min().item() < 0:
        raise ValueError("Negative class index")

    if targets.max().item() >= num_classes:
        raise ValueError("Class index out of range")

    counts = torch.bincount(
        targets,
        minlength=num_classes,
    ).float()

    if torch.any(counts == 0).item():
        raise ValueError("Missing training class")

    return targets.numel() / (num_classes * counts)
