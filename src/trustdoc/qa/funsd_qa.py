import re
from collections.abc import Sequence

import numpy as np

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.schemas.document import BoundingBox
from trustdoc.schemas.qa import QAExample

ALNUM_RE = re.compile(r"[a-z0-9]+")


def clean_question_label(raw_text: str) -> str:
    """Strip trailing punctuation/whitespace from a FUNSD question field."""
    return re.sub(r"[:?\s]+$", "", raw_text.strip())


def format_qa_prompt(question_label: str) -> str:
    """Format a FUNSD question label as a natural-language QA query."""
    clean = clean_question_label(question_label)
    if clean.endswith("?"):
        return clean
    return f"What is the {clean}?"


def build_funsd_qa_examples(
    documents: Sequence[FUNSDDocument],
    unanswerable_ratio: float = 0.35,
    seed: int = 42,
    max_answerable_per_doc: int | None = None,
) -> list[QAExample]:
    """Build answerable and cross-document unanswerable QA pairs from FUNSD links."""
    if not 0.0 <= unanswerable_ratio < 1.0:
        raise ValueError("unanswerable_ratio must be in [0, 1)")

    answerable: list[QAExample] = []
    doc_question_vocab: dict[str, set[str]] = {}
    doc_text_lower: dict[str, str] = {}

    for doc in documents:
        entities_by_id = {entity["id"]: entity for entity in doc.entities}
        doc_question_vocab[doc.document_id] = set()
        doc_text_lower[doc.document_id] = " ".join(
            str(e.get("text", "")).lower() for e in doc.entities
        )
        doc_count = 0

        ordered_entities = sorted(
            enumerate(doc.entities),
            key=lambda item: (item[1]["box"][1], item[1]["box"][0], item[0]),
        )

        for _, entity in ordered_entities:
            if entity["label"] != "question":
                continue
            raw_q = str(entity.get("text", "")).strip()
            clean_q = clean_question_label(raw_q)
            if len("".join(ALNUM_RE.findall(clean_q.lower()))) < 2:
                continue

            doc_question_vocab[doc.document_id].add(clean_q.lower())

            linked_answers: list[str] = []
            linked_boxes: list[BoundingBox] = []
            for a, b in entity.get("linking", []):
                target_id = b if a == entity["id"] else a
                target = entities_by_id.get(target_id)
                if target is None or target.get("label") != "answer":
                    continue
                ans_text = str(target.get("text", "")).strip()
                if not ans_text:
                    continue
                linked_answers.append(ans_text)
                x1, y1, x2, y2 = target["box"]
                linked_boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2))

            if not linked_answers:
                continue

            qx1, qy1, qx2, qy2 = entity["box"]
            answerable.append(
                QAExample(
                    example_id=f"{doc.document_id}_q_{entity['id']}",
                    document_id=doc.document_id,
                    question=format_qa_prompt(raw_q),
                    question_text_raw=raw_q,
                    answers=linked_answers,
                    is_answerable=True,
                    question_box=BoundingBox(x1=qx1, y1=qy1, x2=qx2, y2=qy2),
                    answer_boxes=linked_boxes,
                )
            )
            doc_count += 1
            if max_answerable_per_doc is not None and doc_count >= max_answerable_per_doc:
                break

    if unanswerable_ratio == 0.0 or len(documents) < 2 or not answerable:
        return answerable

    rng = np.random.default_rng(seed)
    n_unans = round(len(answerable) * unanswerable_ratio / (1.0 - unanswerable_ratio))
    doc_ids = [doc.document_id for doc in documents]
    candidate_pool = list(answerable)
    rng.shuffle(candidate_pool)

    unanswerable: list[QAExample] = []
    idx = 0
    attempts = 0
    max_attempts = max(n_unans * 10, 50)

    while len(unanswerable) < n_unans and attempts < max_attempts:
        src = candidate_pool[idx % len(candidate_pool)]
        idx += 1
        attempts += 1

        target_doc_id = str(rng.choice(doc_ids))
        if target_doc_id == src.document_id:
            continue

        key = clean_question_label(src.question_text_raw).lower()
        if key in doc_question_vocab[target_doc_id] or key in doc_text_lower[target_doc_id]:
            continue

        unanswerable.append(
            QAExample(
                example_id=f"{target_doc_id}_unans_{len(unanswerable)}",
                document_id=target_doc_id,
                question=src.question,
                question_text_raw=src.question_text_raw,
                answers=[],
                is_answerable=False,
                question_box=None,
                answer_boxes=[],
                unanswerable_reason=f"cross_doc_swap_from_{src.document_id}",
            )
        )

    return answerable + unanswerable
