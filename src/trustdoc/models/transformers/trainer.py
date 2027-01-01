from copy import deepcopy
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from trustdoc.datasets.funsd_entities import EntityWordSequence
from trustdoc.evaluation import FUNSD_LABELS, compute_classification_metrics
from trustdoc.models.transformers.funsd_sequence import (
    ChunkDataset,
    EncodedDocumentChunk,
    collate_chunks,
    predict_entity_probabilities,
)


def set_deterministic_seed(seed: int) -> None:
    """Set Python/NumPy/PyTorch seeds for reproducible fine-tuning."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def train_token_classifier(
    model: torch.nn.Module,
    train_chunks: list[EncodedDocumentChunk],
    val_chunks: list[EncodedDocumentChunk],
    val_sequences: list[EntityWordSequence],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[list[dict[str, float | int]], int, float]:
    """Fine-tune a Transformer token classifier and restore best validation macro-F1 state."""
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")

    set_deterministic_seed(seed)
    model = model.to(device)

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ChunkDataset(train_chunks),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_chunks,
        generator=generator,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history: list[dict[str, float | int]] = []
    best_f1 = -float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None

    start_time = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (batch_inputs, batch_labels) in enumerate(loader, start=1):
            moved = {key: val.to(device) for key, val in batch_inputs.items()}
            labels = batch_labels.to(device)

            outputs = model(**moved, labels=labels)
            raw_loss = outputs.loss
            scaled_loss = raw_loss / gradient_accumulation_steps
            scaled_loss.backward()

            if step_idx % gradient_accumulation_steps == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if device.type == "mps":
                torch.mps.synchronize()
                if step_idx % 20 == 0:
                    torch.mps.empty_cache()

            total_loss += float(raw_loss.item())
            steps += 1

        val_probs, val_targets, _, _, _ = predict_entity_probabilities(
            model,
            val_chunks,
            val_sequences,
            device=device,
            batch_size=batch_size,
        )
        val_metrics, _, _ = compute_classification_metrics(
            val_targets,
            val_probs,
            labels=FUNSD_LABELS,
        )

        record: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": total_loss / max(steps, 1),
            "val_loss": val_metrics.loss,
            "val_accuracy": val_metrics.accuracy,
            "val_macro_f1": val_metrics.macro_f1,
        }
        history.append(record)

        if val_metrics.macro_f1 > best_f1:
            best_f1 = val_metrics.macro_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in deepcopy(model.state_dict()).items()}

        if verbose:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train loss: {record['train_loss']:.4f} | "
                f"Val loss: {record['val_loss']:.4f} | "
                f"Val Acc: {record['val_accuracy']:.4%} | "
                f"Val F1: {record['val_macro_f1']:.4f}",
                flush=True,
            )

        if device.type == "mps":
            torch.mps.empty_cache()

    runtime = perf_counter() - start_time
    if best_state is None:
        raise RuntimeError("No valid checkpoint recorded")

    model.load_state_dict(best_state)
    model = model.to(device)
    model.eval()

    return history, best_epoch, runtime
