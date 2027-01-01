import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

from trustdoc.schemas.qa import DocumentRegion, RetrievedRegion

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_retrieval(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """Okapi BM25 retriever over a single document's regions."""

    def __init__(
        self,
        regions: Sequence[DocumentRegion],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.regions = list(regions)
        self.k1 = k1
        self.b = b

        self.doc_tokens = [tokenize_for_retrieval(r.text) for r in self.regions]
        self.doc_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.lengths = np.asarray([len(t) for t in self.doc_tokens], dtype=np.float64)
        self.avg_len = float(np.mean(self.lengths)) if len(self.lengths) else 1.0
        self.avg_len = max(self.avg_len, 1.0)

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1

        n = len(self.regions)
        self.idf = {
            term: math.log((n - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedRegion]:
        if not self.regions or top_k <= 0:
            return []

        q_tokens = tokenize_for_retrieval(query)
        scores = np.zeros(len(self.regions), dtype=np.float64)

        for idx, freq in enumerate(self.doc_freqs):
            doc_len = self.lengths[idx]
            norm = 1.0 - self.b + self.b * (doc_len / self.avg_len)
            score = 0.0
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            scores[idx] = score

        order = np.argsort(-scores, kind="mergesort")[:top_k]
        return [
            RetrievedRegion(
                region=self.regions[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(order, start=1)
        ]


class TFIDFRetriever:
    """Word + character n-gram TF-IDF cosine retriever (robust to OCR typos)."""

    def __init__(self, regions: Sequence[DocumentRegion]):
        self.regions = list(regions)
        texts = [r.text for r in self.regions]
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        if any(t.strip() for t in texts):
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=True,
            )
            self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedRegion]:
        if not self.regions or top_k <= 0 or self.vectorizer is None or self.matrix is None:
            return []

        q_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ q_vec.T).toarray().ravel()
        order = np.argsort(-scores, kind="mergesort")[:top_k]
        return [
            RetrievedRegion(
                region=self.regions[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(order, start=1)
        ]


class DenseMiniLMRetriever:
    """Dense bi-encoder retriever using all-MiniLM-L6-v2 mean-pooled embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | torch.device = "cpu",
    ):
        self.model_name = model_name
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            embeddings.append(normalized.cpu().numpy())

        return np.vstack(embeddings)

    def retrieve_from_embeddings(
        self,
        query: str,
        regions: Sequence[DocumentRegion],
        region_embeddings: np.ndarray,
        top_k: int = 5,
    ) -> list[RetrievedRegion]:
        if not regions or top_k <= 0:
            return []
        q_emb = self.encode_texts([query])[0]
        scores = region_embeddings @ q_emb
        order = np.argsort(-scores, kind="mergesort")[:top_k]
        return [
            RetrievedRegion(
                region=regions[int(idx)],
                score=float(scores[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(order, start=1)
        ]
