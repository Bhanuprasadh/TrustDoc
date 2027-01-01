from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.datasets.funsd_entities import (
    chunk_word_indices,
    extract_ocr_word_sequence,
    extract_oracle_word_sequence,
    normalize_box_1000,
    pool_word_logits_to_entities,
)
from trustdoc.models.transformers import (
    ChunkDataset,
    collate_chunks,
    encode_document_chunks,
    predict_entity_probabilities,
)
from trustdoc.schemas import (
    BoundingBox,
    DocumentQualityMetrics,
    OCRDocumentResult,
    OCRLine,
)


class DummyTokenizer:
    """Minimal word-splitting tokenizer implementing word_ids() for offline unit tests."""

    def tokenize(self, text: str) -> list[str]:
        return text.split("-") if "-" in text else [text]

    def __call__(
        self,
        words: list[str],
        is_split_into_words: bool = True,
        truncation: bool = True,
        max_length: int = 16,
        padding: bool | str = False,
        return_tensors: str = "pt",
    ):
        assert is_split_into_words and truncation
        assert return_tensors == "pt"

        tokens: list[int] = [101]
        word_ids: list[int | None] = [None]
        for idx, word in enumerate(words):
            for _ in self.tokenize(word):
                if len(tokens) >= max_length - 1:
                    break
                tokens.append(1000 + idx)
                word_ids.append(idx)
        tokens.append(102)
        word_ids.append(None)

        if padding == "max_length":
            while len(tokens) < max_length:
                tokens.append(0)
                word_ids.append(None)

        attention_mask = [1 if t != 0 else 0 for t in tokens]

        class _Enc(dict):
            def word_ids(self, batch_index: int = 0) -> list[int | None]:
                assert batch_index == 0
                return word_ids

        return _Enc(
            input_ids=torch.tensor([tokens], dtype=torch.long),
            attention_mask=torch.tensor([attention_mask], dtype=torch.long),
        )


class DummyTokenClassifier(nn.Module):
    def __init__(self, num_labels: int = 4):
        super().__init__()
        self.proj = nn.Linear(1, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        x = (input_ids > 0).float().unsqueeze(-1)
        return SimpleNamespace(logits=self.proj(x))


def test_normalize_box_1000():
    assert normalize_box_1000([50, 100, 150, 200], 200, 400) == [250, 250, 750, 500]


def test_oracle_and_ocr_sequences_and_pooling(tmp_path):
    img_path = tmp_path / "form.png"
    Image.new("RGB", (200, 200), color="white").save(img_path)

    doc = FUNSDDocument(
        document_id="doc1",
        split="train",
        image_path=img_path,
        annotation_path=Path("doc1.json"),
        width=200,
        height=200,
        entities=[
            {
                "id": 10,
                "text": "Invoice",
                "box": [10, 50, 80, 70],
                "label": "question",
                "words": [{"text": "Invoice", "box": [10, 50, 80, 70]}],
                "linking": [],
            },
            {
                "id": 5,
                "text": "HEADER",
                "box": [20, 10, 120, 30],
                "label": "header",
                "words": [{"text": "HEADER", "box": [20, 10, 120, 30]}],
                "linking": [],
            },
            {
                "id": 12,
                "text": "",
                "box": [20, 90, 40, 110],
                "label": "other",
                "words": [],
                "linking": [],
            },
        ],
    )

    seq = extract_oracle_word_sequence(doc)
    # Sorted top-to-bottom: entity 5 (y=10), entity 10 (y=50), entity 12 (y=90)
    assert seq.entity_ids == [5, 10, 12]
    assert seq.words == ["HEADER", "Invoice", "[EMPTY]"]

    ocr_doc = OCRDocumentResult(
        document_id="doc1",
        width=200,
        height=200,
        lines=[OCRLine(text="HEADER", box=BoundingBox(x1=20, y1=10, x2=120, y2=30), confidence=0.9)],
        quality=DocumentQualityMetrics(
            width=200,
            height=200,
            laplacian_variance=100.0,
            mean_intensity=240.0,
            contrast_std=20.0,
            foreground_ratio=0.05,
            ocr_line_count=1,
            mean_ocr_confidence=0.9,
            min_ocr_confidence=0.9,
            low_conf_ratio=0.0,
        ),
        runtime_seconds=0.1,
    )
    ocr_seq = extract_ocr_word_sequence(doc, ocr_doc)
    assert ocr_seq.entity_ids == [5, 10, 12]
    assert ocr_seq.words == ["HEADER", "[UNK]", "[UNK]"]

    logits = np.array([[4.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 4.0]])
    probs = pool_word_logits_to_entities(logits, seq.word_entity_indices, num_entities=3)
    assert probs.shape == (3, 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert probs.argmax(axis=1).tolist() == [0, 1, 3]


def test_chunking_encoding_and_inference(tmp_path):
    tok = DummyTokenizer()
    words = [f"w-{i}" for i in range(6)]
    chunks_meta = chunk_word_indices(tok, words, max_subwords=5, context_overlap_words=1)
    assert len(chunks_meta) >= 2
    assert chunks_meta[0][2] == 0
    assert chunks_meta[-1][1] == len(words)

    img_path = tmp_path / "form2.png"
    Image.new("RGB", (100, 100), color="white").save(img_path)
    doc = FUNSDDocument(
        document_id="doc2",
        split="train",
        image_path=img_path,
        annotation_path=Path("doc2.json"),
        width=100,
        height=100,
        entities=[
            {
                "id": 0,
                "text": "a-b c-d e-f",
                "box": [10, 10, 90, 30],
                "label": "answer",
                "words": [
                    {"text": "a-b", "box": [10, 10, 30, 30]},
                    {"text": "c-d", "box": [35, 10, 60, 30]},
                    {"text": "e-f", "box": [65, 10, 90, 30]},
                ],
                "linking": [],
            }
        ],
    )
    seq = extract_oracle_word_sequence(doc)
    encoded = encode_document_chunks(
        0,
        doc,
        seq,
        tokenizer=tok,
        processor=None,
        max_length=16,
        max_subwords=4,
        context_overlap_words=1,
    )
    assert len(encoded) >= 1

    ds = ChunkDataset(encoded)
    batch_inputs, batch_labels = collate_chunks(list(ds))
    assert batch_labels.shape[0] == len(ds)
    assert batch_inputs["input_ids"].shape == batch_labels.shape

    probs, targets, _, doc_ids, ent_ids = predict_entity_probabilities(
        DummyTokenClassifier(),
        encoded,
        [seq],
        device=torch.device("cpu"),
        batch_size=2,
    )
    assert probs.shape == (1, 4)
    assert targets.tolist() == [2]
    assert doc_ids == ["doc2"]
    assert ent_ids == [0]
