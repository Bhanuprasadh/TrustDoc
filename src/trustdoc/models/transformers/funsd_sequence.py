from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.datasets.funsd_entities import (
    EntityWordSequence,
    chunk_word_indices,
    pool_word_logits_to_entities,
)


@dataclass
class EncodedDocumentChunk:
    """Single tokenized chunk for either text-only or LayoutLMv3 models."""

    doc_index: int
    start_word: int
    primary_start_word: int
    end_word: int
    word_ids: list[int | None]
    inputs: dict[str, torch.Tensor]
    labels: torch.Tensor


def encode_document_chunks(
    doc_index: int,
    document: FUNSDDocument,
    sequence: EntityWordSequence,
    tokenizer: Any,
    processor: Any | None = None,
    use_image: bool = False,
    max_length: int = 512,
    max_subwords: int = 470,
    context_overlap_words: int = 32,
) -> list[EncodedDocumentChunk]:
    """Encode a document's word sequence into 512-token Transformer chunks."""
    chunks_meta = chunk_word_indices(
        tokenizer,
        sequence.words,
        max_subwords=max_subwords,
        context_overlap_words=context_overlap_words,
    )
    encoded_chunks: list[EncodedDocumentChunk] = []

    image: Image.Image | None = None
    if processor is not None:
        if use_image:
            with Image.open(document.image_path) as raw_img:
                image = raw_img.convert("RGB")
        else:
            image = Image.new("RGB", (document.width, document.height), color=(255, 255, 255))

    for start, end, primary_start in chunks_meta:
        chunk_words = sequence.words[start:end]
        chunk_boxes = sequence.boxes[start:end]
        chunk_labels = sequence.word_labels[start:end]

        if processor is not None:
            encoding = processor(
                image,
                chunk_words,
                boxes=chunk_boxes,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_tensors="pt",
            )
        else:
            encoding = tokenizer(
                chunk_words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_tensors="pt",
            )

        raw_word_ids = encoding.word_ids(batch_index=0)
        labels_list: list[int] = []
        seen_word_ids: set[int] = set()

        for word_id in raw_word_ids:
            if word_id is None:
                labels_list.append(-100)
                continue
            global_word_idx = start + word_id
            if global_word_idx < primary_start or word_id in seen_word_ids:
                labels_list.append(-100)
            else:
                seen_word_ids.add(word_id)
                labels_list.append(chunk_labels[word_id])

        inputs = {key: value.squeeze(0) for key, value in encoding.items()}
        encoded_chunks.append(
            EncodedDocumentChunk(
                doc_index=doc_index,
                start_word=start,
                primary_start_word=primary_start,
                end_word=end,
                word_ids=raw_word_ids,
                inputs=inputs,
                labels=torch.tensor(labels_list, dtype=torch.long),
            )
        )

    return encoded_chunks


class ChunkDataset(Dataset):
    """PyTorch Dataset wrapping pre-encoded Transformer document chunks."""

    def __init__(self, chunks: list[EncodedDocumentChunk]):
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        chunk = self.chunks[index]
        return chunk.inputs, chunk.labels


def _pad_sequence_tensors(tensors: list[torch.Tensor], pad_value: int = 0) -> torch.Tensor:
    """Pad variable-length 1D/2D token tensors along dimension 0 to batch max length."""
    max_len = max(t.shape[0] for t in tensors)
    if all(t.shape[0] == max_len for t in tensors):
        return torch.stack(tensors)

    padded: list[torch.Tensor] = []
    for tensor in tensors:
        pad_len = max_len - tensor.shape[0]
        if pad_len == 0:
            padded.append(tensor)
        elif tensor.ndim == 1:
            pad = torch.full((pad_len,), pad_value, dtype=tensor.dtype)
            padded.append(torch.cat([tensor, pad], dim=0))
        else:
            pad = torch.full((pad_len, *tensor.shape[1:]), pad_value, dtype=tensor.dtype)
            padded.append(torch.cat([tensor, pad], dim=0))
    return torch.stack(padded)


def collate_chunks(
    batch: list[tuple[dict[str, torch.Tensor], torch.Tensor]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Collate chunk dictionaries and label tensors with dynamic batch padding."""
    keys = batch[0][0].keys()
    collated_inputs: dict[str, torch.Tensor] = {}
    for key in keys:
        tensors = [item[0][key] for item in batch]
        if key == "pixel_values":
            collated_inputs[key] = torch.stack(tensors)
        else:
            collated_inputs[key] = _pad_sequence_tensors(tensors, pad_value=0)
    collated_labels = _pad_sequence_tensors([item[1] for item in batch], pad_value=-100)
    return collated_inputs, collated_labels


@torch.no_grad()
def predict_entity_probabilities(
    model: torch.nn.Module,
    chunks: list[EncodedDocumentChunk],
    sequences: list[EntityWordSequence],
    device: torch.device,
    batch_size: int = 4,
    num_labels: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    """Run batched chunk inference and pool word logits back to entity probabilities."""
    model.eval()
    doc_word_logits = [
        np.zeros((len(seq.words), num_labels), dtype=np.float64) for seq in sequences
    ]
    doc_word_counts = [np.zeros(len(seq.words), dtype=np.int64) for seq in sequences]

    for start_idx in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start_idx : start_idx + batch_size]
        keys = batch_chunks[0].inputs.keys()
        batch_inputs: dict[str, torch.Tensor] = {}
        for key in keys:
            tensors = [chunk.inputs[key] for chunk in batch_chunks]
            if key == "pixel_values":
                batch_inputs[key] = torch.stack(tensors).to(device)
            else:
                batch_inputs[key] = _pad_sequence_tensors(tensors, pad_value=0).to(device)
        logits = model(**batch_inputs).logits.detach().cpu().numpy()

        for chunk_pos, chunk in enumerate(batch_chunks):
            seq_logits = logits[chunk_pos]
            for token_idx, word_id in enumerate(chunk.word_ids):
                if word_id is None:
                    continue
                global_word_idx = chunk.start_word + word_id
                if global_word_idx < chunk.primary_start_word:
                    continue
                # Average all subwords belonging to the word.
                doc_word_logits[chunk.doc_index][global_word_idx] += seq_logits[token_idx]
                doc_word_counts[chunk.doc_index][global_word_idx] += 1

    all_probs: list[np.ndarray] = []
    all_targets: list[int] = []
    all_doc_ids: list[str] = []
    all_entity_ids: list[int] = []

    for doc_idx, seq in enumerate(sequences):
        counts = np.maximum(doc_word_counts[doc_idx], 1)
        avg_word_logits = doc_word_logits[doc_idx] / counts[:, None]
        probs = pool_word_logits_to_entities(
            avg_word_logits,
            seq.word_entity_indices,
            num_entities=len(seq.entity_labels),
        )
        all_probs.append(probs)
        all_targets.extend(seq.entity_labels)
        all_doc_ids.extend([seq.document_id] * len(seq.entity_labels))
        all_entity_ids.extend(seq.entity_ids)

    return (
        np.vstack(all_probs),
        np.asarray(all_targets, dtype=np.int64),
        np.asarray(all_doc_ids),
        all_doc_ids,
        all_entity_ids,
    )
