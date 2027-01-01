from collections.abc import Sequence
from time import perf_counter

import torch
from PIL import Image
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    LayoutLMForQuestionAnswering,
)

from trustdoc.datasets.funsd_entities import normalize_box_1000
from trustdoc.hf_loader import load_hf_pretrained
from trustdoc.schemas.qa import QAExample, QAPrediction, RetrievedRegion


def _extract_best_span(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tokenizer,
    context_start_idx: int,
    max_answer_len: int = 24,
) -> tuple[str, float, float]:
    """Decode best non-empty extractive answer span and SQuAD2 null margin."""
    start_scores = start_logits.detach().cpu()
    end_scores = end_logits.detach().cpu()
    null_score = float(start_scores[0].item() + end_scores[0].item())

    seq_len = int(input_ids.shape[0])
    best_score = -float("inf")
    best_span = (0, 0)

    for s_idx in range(context_start_idx, seq_len):
        for e_idx in range(s_idx, min(seq_len, s_idx + max_answer_len)):
            score = float(start_scores[s_idx].item() + end_scores[e_idx].item())
            if score > best_score:
                best_score = score
                best_span = (s_idx, e_idx)

    margin = best_score - null_score
    if best_span[0] == 0 or margin <= 0.0:
        return "", 0.0, margin

    # Confidence from normalized span probability & SQuAD2 non-null margin.
    start_probs = torch.softmax(start_scores, dim=0)
    end_probs = torch.softmax(end_scores, dim=0)
    span_prob = float((start_probs[best_span[0]] * end_probs[best_span[1]]).item())
    answer_prob = float(torch.sigmoid(torch.tensor(margin)).item())
    confidence = float(min(1.0, max(0.0, 0.5 * span_prob + 0.5 * answer_prob)))

    answer_ids = input_ids[best_span[0] : best_span[1] + 1].tolist()
    text = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    if not text:
        return "", 0.0, margin

    return text, confidence, margin


class ExtractiveQABaseline:
    """Text-only extractive QA over retrieved evidence context (RoBERTa-SQuAD2)."""

    def __init__(
        self,
        model_name: str = "deepset/roberta-base-squad2",
        device: str | torch.device = "cpu",
        max_length: int = 384,
    ):
        self.model_name = model_name
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = load_hf_pretrained(AutoTokenizer, model_name)
        model = load_hf_pretrained(AutoModelForQuestionAnswering, model_name)
        model.to(self.device)  # type: ignore[arg-type]
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        example: QAExample,
        retrieved: Sequence[RetrievedRegion],
        evidence_text: str,
    ) -> QAPrediction:
        t0 = perf_counter()
        if not evidence_text.strip():
            return QAPrediction(
                example_id=example.example_id,
                document_id=example.document_id,
                question=example.question,
                predicted_answer="",
                confidence=0.0,
                score_margin=None,
                retrieved_regions=list(retrieved),
                evidence_text="",
                latency_ms=(perf_counter() - t0) * 1000.0,
            )

        encoded = self.tokenizer(
            example.question,
            evidence_text,
            truncation="only_second",
            max_length=self.max_length,
            return_tensors="pt",
        )
        seq_ids = encoded.sequence_ids(0)
        context_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]
        context_start = context_indices[0] if context_indices else 1

        inputs = {k: v.to(self.device) for k, v in encoded.items()}
        outputs = self.model(**inputs)

        answer, conf, margin = _extract_best_span(
            outputs.start_logits[0],
            outputs.end_logits[0],
            encoded["input_ids"][0],
            self.tokenizer,
            context_start_idx=context_start,
        )
        latency_ms = (perf_counter() - t0) * 1000.0

        return QAPrediction(
            example_id=example.example_id,
            document_id=example.document_id,
            question=example.question,
            predicted_answer=answer,
            confidence=conf,
            score_margin=margin,
            retrieved_regions=list(retrieved),
            evidence_text=evidence_text,
            latency_ms=latency_ms,
        )


class LayoutLMDocQABaseline:
    """Layout-aware extractive DocQA using impira/layoutlm-document-qa."""

    def __init__(
        self,
        model_name: str = "impira/layoutlm-document-qa",
        device: str | torch.device = "cpu",
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = load_hf_pretrained(AutoTokenizer, model_name)
        model = load_hf_pretrained(LayoutLMForQuestionAnswering, model_name)
        model.to(self.device)  # type: ignore[arg-type]
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        example: QAExample,
        retrieved: Sequence[RetrievedRegion],
        image_width: int,
        image_height: int,
        image_path: str | None = None,
    ) -> QAPrediction:
        t0 = perf_counter()
        ordered = sorted(retrieved, key=lambda item: (item.region.box.y1, item.region.box.x1))

        words: list[str] = []
        boxes: list[list[int]] = []
        for item in ordered:
            norm_box = normalize_box_1000(item.region.box.to_list(), image_width, image_height)
            for token in item.region.text.split():
                if token.strip():
                    words.append(token.strip())
                    boxes.append(norm_box)

        evidence_text = " ".join(words)
        if not words:
            return QAPrediction(
                example_id=example.example_id,
                document_id=example.document_id,
                question=example.question,
                predicted_answer="",
                confidence=0.0,
                score_margin=None,
                retrieved_regions=list(retrieved),
                evidence_text="",
                latency_ms=(perf_counter() - t0) * 1000.0,
            )

        q_tokens = example.question.split()
        all_words = q_tokens + words
        all_boxes = [[0, 0, 0, 0]] * len(q_tokens) + boxes

        input_ids: list[int] = [self.tokenizer.cls_token_id]
        bbox_list: list[list[int]] = [[0, 0, 0, 0]]
        context_start = 1

        for idx, (word, box) in enumerate(zip(all_words, all_boxes, strict=True)):
            if idx == len(q_tokens):
                input_ids.append(self.tokenizer.sep_token_id)
                bbox_list.append([0, 0, 0, 0])
                context_start = len(input_ids)
            sub_ids = self.tokenizer.encode(word, add_special_tokens=False)
            for sid in sub_ids:
                if len(input_ids) >= self.max_length - 1:
                    break
                input_ids.append(sid)
                bbox_list.append(box)
            if len(input_ids) >= self.max_length - 1:
                break

        input_ids.append(self.tokenizer.sep_token_id)
        bbox_list.append([1000, 1000, 1000, 1000])

        id_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        mask_tensor = torch.ones_like(id_tensor)
        bbox_tensor = torch.tensor([bbox_list], dtype=torch.long, device=self.device)

        # Keep image_path optional for future multimodal visual-backbone extensions.
        if image_path is not None:
            _ = Image.open(image_path).size

        outputs = self.model(
            input_ids=id_tensor,
            attention_mask=mask_tensor,
            bbox=bbox_tensor,
        )

        answer, conf, margin = _extract_best_span(
            outputs.start_logits[0],
            outputs.end_logits[0],
            id_tensor[0],
            self.tokenizer,
            context_start_idx=context_start,
        )
        latency_ms = (perf_counter() - t0) * 1000.0

        return QAPrediction(
            example_id=example.example_id,
            document_id=example.document_id,
            question=example.question,
            predicted_answer=answer,
            confidence=conf,
            score_margin=margin,
            retrieved_regions=list(retrieved),
            evidence_text=evidence_text,
            latency_ms=latency_ms,
        )
