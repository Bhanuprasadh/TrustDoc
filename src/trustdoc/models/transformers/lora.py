import math
from collections.abc import Sequence

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper around a frozen nn.Linear layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        if alpha <= 0.0:
            raise ValueError("LoRA alpha must be positive")

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.merged = False

        # Freeze original pretrained linear weights and bias.
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        self.lora_a = nn.Parameter(torch.empty(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.merged:
            return base_out
        lora_out = (self.dropout(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Fold LoRA low-rank update into base weight for zero-overhead inference."""
        if self.merged:
            return
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base_layer.weight.add_(delta.to(self.base_layer.weight.dtype))
        self.merged = True


def apply_lora_to_model(
    model: nn.Module,
    target_modules: Sequence[str] = ("query", "value", "q_lin", "v_lin"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    unfreeze_head_names: Sequence[str] = ("classifier", "qa_outputs"),
) -> int:
    """Freeze backbone, inject LoRALinear into target modules, and keep task head trainable."""
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for module_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = module_name.rsplit(".", maxsplit=1)[-1]
        if leaf in target_modules:
            parent_name = module_name.rsplit(".", maxsplit=1)[0] if "." in module_name else ""
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(
                parent,
                leaf,
                LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
            )
            replaced += 1
        elif any(head in module_name for head in unfreeze_head_names):
            module.weight.requires_grad_(True)
            if module.bias is not None:
                module.bias.requires_grad_(True)

    return replaced


def merge_all_lora_weights(model: nn.Module) -> int:
    """Merge all LoRALinear modules in a model for zero-latency inference."""
    merged_count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge_weights()
            merged_count += 1
    return merged_count


def count_parameter_efficiency(model: nn.Module) -> dict[str, float | int]:
    """Summarize total vs trainable parameter counts and percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ratio = (100.0 * trainable / total) if total else 0.0
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent": ratio,
    }
