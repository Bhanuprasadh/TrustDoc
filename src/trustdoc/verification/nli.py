from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from trustdoc.hf_loader import load_hf_pretrained
from trustdoc.schemas.qa import DocumentRegion


def build_verification_premise(
    anchor_region: DocumentRegion | None,
    answer_region: DocumentRegion | None,
    all_regions: Sequence[DocumentRegion],
    max_context_regions: int = 4,
) -> str:
    """Build a compact local evidence snippet around anchor and answer regions."""
    selected: list[DocumentRegion] = []
    seen: set[str] = set()

    for reg in (anchor_region, answer_region):
        if reg is not None and reg.region_id not in seen:
            selected.append(reg)
            seen.add(reg.region_id)

    if anchor_region is not None and len(selected) < max_context_regions:
        ax, ay = anchor_region.box.center
        nearby = sorted(
            (r for r in all_regions if r.region_id not in seen),
            key=lambda r: (r.box.center[0] - ax) ** 2 + (r.box.center[1] - ay) ** 2,
        )
        for reg in nearby[: max_context_regions - len(selected)]:
            selected.append(reg)
            seen.add(reg.region_id)

    ordered = sorted(selected, key=lambda r: (r.box.y1, r.box.x1))
    return " | ".join(r.text.strip() for r in ordered if r.text.strip())


def describe_spatial_relation(
    anchor_region: DocumentRegion | None,
    answer_region: DocumentRegion | None,
) -> str:
    """Summarize 2D geometric relation between a question anchor and candidate answer box."""
    if anchor_region is None or answer_region is None:
        return "no matched question-answer region pair"
    if anchor_region.region_id == answer_region.region_id:
        return "same text block"

    ax, ay = anchor_region.box.center
    bx, by = answer_region.box.center
    dx = bx - ax
    dy = by - ay
    dist = round(float(np.hypot(dx, dy)))

    if abs(dy) <= 30.0:
        direction = "right-adjacent on same row" if dx >= 0 else "left on same row"
    elif dy > 0 and (abs(dx) <= 45.0 or abs(answer_region.box.x1 - anchor_region.box.x1) <= 45.0):
        direction = "directly below"
    elif dy < 0:
        direction = "above"
    else:
        direction = "nearby"
    return f"{direction}, distance {dist} px"


def build_structured_verification_premise(
    anchor_region: DocumentRegion | None,
    answer_region: DocumentRegion | None,
    all_regions: Sequence[DocumentRegion],
    max_context_regions: int = 4,
) -> str:
    """Linearize 2D spatial key-value grounding and local context for structured NLI verification."""
    parts: list[str] = []
    if anchor_region is not None and answer_region is not None:
        rel = describe_spatial_relation(anchor_region, answer_region)
        parts.append(
            f'Document field "{anchor_region.text.strip()}" links ({rel}; '
            f'OCR confidence {answer_region.ocr_confidence:.2f}) to value '
            f'"{answer_region.text.strip()}".'
        )
    elif answer_region is not None:
        parts.append(
            f'No matching question label found on page; candidate text appears in '
            f'"{answer_region.text.strip()}" (OCR confidence {answer_region.ocr_confidence:.2f}).'
        )
    elif anchor_region is not None:
        parts.append(
            f'Document contains field "{anchor_region.text.strip()}", '
            "but no matching candidate answer region was localized."
        )
    else:
        parts.append("Neither question label nor candidate answer could be localized on page.")

    flat_context = build_verification_premise(
        anchor_region, answer_region, all_regions, max_context_regions=max_context_regions
    )
    if flat_context:
        parts.append(f"Local context: {flat_context}")
    return " ".join(parts)


def build_verification_hypothesis(question: str, predicted_answer: str) -> str:
    """Format candidate QA pair as a declarative hypothesis for NLI verification."""
    return f"According to the document, the answer to '{question}' is '{predicted_answer}'."


class NLIVerifier:
    """Lightweight cross-encoder NLI verifier for answer-evidence consistency."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str | torch.device = "cpu",
        max_length: int = 256,
        score_callable: Callable[[Sequence[tuple[str, str]]], list[tuple[float, float]]] | None = None,
        checkpoint_path: Path | None = None,
    ):
        self.model_name = model_name
        self.device = torch.device(device)
        self.max_length = max_length
        self._score_callable = score_callable
        self.checkpoint_path = checkpoint_path
        self.tokenizer: Any = None
        self.model: Any = None
        self.entail_idx = 1
        self.contra_idx = 0

    def _ensure_loaded(self) -> None:
        if self.model is not None or self._score_callable is not None:
            return

        load_source = (
            str(self.checkpoint_path)
            if self.checkpoint_path is not None and self.checkpoint_path.is_dir()
            else self.model_name
        )
        self.tokenizer = load_hf_pretrained(AutoTokenizer, load_source)
        model = load_hf_pretrained(AutoModelForSequenceClassification, load_source)
        model.to(self.device)  # type: ignore[arg-type]
        model.eval()
        self.model = model

        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        for idx, label in id2label.items():
            if "entail" in label:
                self.entail_idx = idx
            elif "contradict" in label:
                self.contra_idx = idx

    @torch.no_grad()
    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        batch_size: int = 16,
    ) -> list[tuple[float, float]]:
        """Return (entailment_prob, contradiction_prob) for each (premise, hypothesis) pair."""
        if not pairs:
            return []

        if self._score_callable is not None:
            return self._score_callable(pairs)

        self._ensure_loaded()
        assert self.tokenizer is not None and self.model is not None

        results: list[tuple[float, float]] = []
        for start in range(0, len(pairs), batch_size):
            batch = list(pairs[start : start + batch_size])
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            encoded = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=1).detach().cpu().tolist()
            for row in probs:
                results.append((float(row[self.entail_idx]), float(row[self.contra_idx])))
        return results
