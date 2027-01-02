from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from trustdoc.hf_loader import load_hf_pretrained
from trustdoc.models.transformers.lora import (
    apply_lora_to_model,
    count_parameter_efficiency,
    merge_all_lora_weights,
)


class _NLIPairDataset(Dataset[tuple[str, str, int]]):
    def __init__(self, pairs: Sequence[tuple[str, str]], labels: Sequence[int]):
        self.pairs = list(pairs)
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, int]:
        p, h = self.pairs[idx]
        return p, h, self.labels[idx]


@dataclass(frozen=True)
class LoRANLITrainSummary:
    """Training and parameter-efficiency summary for LoRA-adapted NLI verifier."""

    total_parameters: int
    trainable_parameters: int
    trainable_percent: float
    best_val_auroc: float
    best_val_loss: float
    train_runtime_seconds: float
    checkpoint_dir: str


def _resolve_nli_indices(model: Any) -> tuple[int, int]:
    entail_idx = 1
    contra_idx = 0
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    for idx, label in id2label.items():
        if "entail" in label:
            entail_idx = idx
        elif "contradict" in label:
            contra_idx = idx
    return entail_idx, contra_idx


@torch.no_grad()
def _evaluate_binary_auroc(
    model: nn.Module,
    loader: DataLoader[tuple[str, str, int]],
    tokenizer,
    entail_idx: int,
    contra_idx: int,
    max_length: int,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses: list[float] = []
    all_probs: list[float] = []
    all_labels: list[int] = []

    for premises, hypotheses, labels in loader:
        enc = tokenizer(
            list(premises),
            list(hypotheses),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        y = torch.as_tensor(labels, dtype=torch.long, device=device)
        logits = model(**enc).logits
        binary_logits = torch.stack([logits[:, contra_idx], logits[:, entail_idx]], dim=1)
        loss = criterion(binary_logits, y)
        probs = torch.softmax(binary_logits, dim=1)[:, 1].cpu().numpy()
        losses.append(float(loss.item()))
        all_probs.extend(probs.tolist())
        all_labels.extend(int(v) for v in labels)

    auroc = (
        float(roc_auc_score(np.asarray(all_labels), np.asarray(all_probs)))
        if len(set(all_labels)) > 1
        else 0.5
    )
    return float(np.mean(losses)) if losses else 0.0, auroc


def train_lora_nli_verifier(
    train_pairs: Sequence[tuple[str, str]],
    train_labels: Sequence[int],
    val_pairs: Sequence[tuple[str, str]],
    val_labels: Sequence[int],
    output_dir: Path,
    model_name: str = "cross-encoder/nli-deberta-v3-small",
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 192,
    seed: int = 42,
    device: str = "cpu",
) -> LoRANLITrainSummary:
    """Adapt NLI cross-encoder with rank-r LoRA, merge weights, and save HuggingFace checkpoint."""
    t0 = perf_counter()
    torch.manual_seed(seed)
    torch_device = torch.device(device)

    tokenizer = load_hf_pretrained(AutoTokenizer, model_name)
    model = load_hf_pretrained(AutoModelForSequenceClassification, model_name)
    model.to(torch_device)
    entail_idx, contra_idx = _resolve_nli_indices(model)

    replaced = apply_lora_to_model(
        model,
        target_modules=("query_proj", "value_proj", "query", "value"),
        rank=rank,
        alpha=alpha,
        dropout=0.05,
        unfreeze_head_names=("classifier",),
    )
    if replaced == 0:
        raise RuntimeError(f"No attention projection layers matched for LoRA in {model_name}")

    eff = count_parameter_efficiency(model)
    train_loader = DataLoader(
        _NLIPairDataset(train_pairs, train_labels),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        _NLIPairDataset(val_pairs, val_labels),
        batch_size=batch_size,
        shuffle=False,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_auroc = -1.0
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _epoch in range(epochs):
        model.train()
        for premises, hypotheses, labels in train_loader:
            enc = tokenizer(
                list(premises),
                list(hypotheses),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(torch_device)
            y = torch.as_tensor(labels, dtype=torch.long, device=torch_device)
            optimizer.zero_grad()
            logits = model(**enc).logits
            binary_logits = torch.stack([logits[:, contra_idx], logits[:, entail_idx]], dim=1)
            loss = criterion(binary_logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

        val_loss, val_auroc = _evaluate_binary_auroc(
            model, val_loader, tokenizer, entail_idx, contra_idx, max_length, torch_device
        )
        if val_auroc > best_auroc or (val_auroc == best_auroc and val_loss < best_val_loss):
            best_auroc = val_auroc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    merge_all_lora_weights(model)
    # Convert LoRALinear wrappers back to plain base nn.Linear for standard HF save_pretrained
    for mod_name, mod in list(model.named_modules()):
        if hasattr(mod, "base_layer") and hasattr(mod, "merge_weights"):
            parent_name = mod_name.rsplit(".", maxsplit=1)[0] if "." in mod_name else ""
            leaf = mod_name.rsplit(".", maxsplit=1)[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, leaf, mod.base_layer)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    return LoRANLITrainSummary(
        total_parameters=int(eff["total_parameters"]),
        trainable_parameters=int(eff["trainable_parameters"]),
        trainable_percent=float(eff["trainable_percent"]),
        best_val_auroc=float(best_auroc),
        best_val_loss=float(best_val_loss),
        train_runtime_seconds=perf_counter() - t0,
        checkpoint_dir=str(output_dir),
    )
