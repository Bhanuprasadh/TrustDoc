import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import RLock
from time import perf_counter
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trustdoc.hf_loader import load_hf_pretrained

DEFAULT_LOCAL_LLM = os.environ.get("TRUSTDOC_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
DEFAULT_OLLAMA_MODEL = os.environ.get("TRUSTDOC_OLLAMA_MODEL", "").strip()
DEFAULT_OLLAMA_URL = os.environ.get("TRUSTDOC_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
FALLBACK_LOCAL_LLM = "Qwen/Qwen2.5-0.5B-Instruct"
_ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"

_QA_SYSTEM_PROMPT = (
    "You are TrustDoc, a precise document intelligence assistant. "
    "Answer the user's current question clearly, naturally, and completely in plain sentences using ONLY "
    "facts explicitly written in the Document Excerpts. "
    "Copy all numbers, phone/fax codes, dates, and names verbatim—never invent or alter any digit. "
    "If part of the question is answered in the excerpts and another part is not, state the supported "
    "facts and briefly note what is absent. "
    f"If none of the question can be answered from the excerpts, reply with ONLY: {_ABSTAIN_TOKEN}"
)

_SUMMARY_SYSTEM_PROMPT = (
    "You are TrustDoc, a precise document intelligence assistant. "
    "Write a concise, readable summary using ONLY facts explicitly written in the document: "
    "start with a 2-sentence overview of what the document is about and who is involved, followed by "
    "3 brief bullet points covering the main facts, dates, or contact/reference details. "
    "Copy every name, date, and number verbatim, and ignore isolated OCR noise characters."
)


@dataclass(frozen=True)
class GeneratedQAAnswer:
    """Grounded response produced by the local generative document assistant."""

    text: str
    abstained: bool
    latency_ms: float
    model_name: str


class GroundedQwenGenerator:
    """Local evidence-grounded generative assistant backed by Qwen2.5-0.5B-Instruct."""

    def __init__(
        self,
        model_name: str = DEFAULT_LOCAL_LLM,
        device: str = "cpu",
        generate_callable: Callable[[str, str, int], str] | None = None,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
    ):
        self.model_name = model_name
        self.device = device
        self._generate_callable = generate_callable
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._lock = RLock()

    def _generate_via_ollama(
        self, system_prompt: str, user_prompt: str, max_new_tokens: int
    ) -> str | None:
        if not self.ollama_model:
            return None
        payload = json.dumps(
            {
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": max_new_tokens},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body.get("message", {}).get("content", "")).strip()
            return content or None
        except (OSError, TimeoutError, ValueError, urllib.error.URLError):
            return None

    def _ensure_loaded(self) -> None:
        if self._generate_callable is not None:
            return
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return
            dtype = torch.bfloat16 if self.device == "cpu" else torch.float32
            try:
                self._tokenizer = load_hf_pretrained(AutoTokenizer, self.model_name)
                model = load_hf_pretrained(AutoModelForCausalLM, self.model_name, dtype=dtype)
            except Exception:
                if self.model_name == FALLBACK_LOCAL_LLM:
                    raise
                self.model_name = FALLBACK_LOCAL_LLM
                self._tokenizer = load_hf_pretrained(AutoTokenizer, self.model_name)
                model = load_hf_pretrained(AutoModelForCausalLM, self.model_name, dtype=dtype)
            model.to(torch.device(self.device))
            model.eval()
            self._model = model

    @torch.no_grad()
    def _generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        if self._generate_callable is not None:
            return self._generate_callable(system_prompt, user_prompt, max_new_tokens).strip()

        if self.ollama_model:
            ollama_reply = self._generate_via_ollama(system_prompt, user_prompt, max_new_tokens)
            if ollama_reply is not None:
                return ollama_reply

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self._tokenizer(prompt_text, return_tensors="pt").to(torch.device(self.device))
        input_len = int(encoded["input_ids"].shape[1])

        outputs = self._model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        generated_ids = outputs[0][input_len:]
        return str(self._tokenizer.decode(generated_ids, skip_special_tokens=True)).strip()

    def answer_from_context(
        self,
        question: str,
        evidence_excerpts: Sequence[str],
        key_value_pairs: Sequence[dict[str, Any]] | None = None,
        extracted_hint: str | None = None,
        chat_history: Sequence[tuple[str, str]] | None = None,
        max_new_tokens: int = 160,
    ) -> GeneratedQAAnswer:
        """Generate a natural, grounded answer constrained strictly to retrieved excerpts."""
        t0 = perf_counter()
        snippets = [s.strip() for s in evidence_excerpts if s.strip()]
        if not snippets and not key_value_pairs:
            return GeneratedQAAnswer(
                text="",
                abstained=True,
                latency_ms=(perf_counter() - t0) * 1000.0,
                model_name=self.model_name,
            )

        blocks: list[str] = []
        if chat_history:
            hist_lines = [
                f"- {q.strip()}"
                for q, _a in list(chat_history)[-2:]
                if q.strip()
            ]
            if hist_lines:
                blocks.append(
                    "Prior User Questions (for pronoun reference only; answer ONLY the Current Question below):\n"
                    + "\n".join(hist_lines)
                )

        if key_value_pairs:
            kv_lines = [f"- {p['key']}: {p['value']}" for p in list(key_value_pairs)[:10]]
            blocks.append("Extracted Key Fields:\n" + "\n".join(kv_lines))

        blocks.append("Document Excerpts:\n" + "\n".join(snippets[:24]))

        if extracted_hint and extracted_hint.strip():
            blocks.append(f"Candidate Span Highlighted by Layout Model: {extracted_hint.strip()}")

        blocks.append(f"Current Question: {question.strip()}")
        user_prompt = "\n\n".join(blocks)

        raw = self._generate(_QA_SYSTEM_PROMPT, user_prompt, max_new_tokens=max_new_tokens)
        abstained = (not raw) or (_ABSTAIN_TOKEN in raw.upper())
        clean_text = "" if abstained else raw

        return GeneratedQAAnswer(
            text=clean_text,
            abstained=abstained,
            latency_ms=(perf_counter() - t0) * 1000.0,
            model_name=self.model_name,
        )

    def summarize_document(
        self,
        excerpts: Sequence[str],
        key_value_pairs: Sequence[dict[str, Any]] | None = None,
        page_count: int = 1,
        max_new_tokens: int = 220,
    ) -> GeneratedQAAnswer:
        """Produce a readable executive overview and key bullets grounded in page text."""
        t0 = perf_counter()
        snippets = [s.strip() for s in excerpts if s.strip()]
        if not snippets and not key_value_pairs:
            return GeneratedQAAnswer(
                text="",
                abstained=True,
                latency_ms=(perf_counter() - t0) * 1000.0,
                model_name=self.model_name,
            )

        blocks = [f"Document Length: {page_count} {'page' if page_count == 1 else 'pages'}"]
        if key_value_pairs:
            kv_lines = [f"- {p['key']}: {p['value']}" for p in list(key_value_pairs)[:12]]
            blocks.append("Extracted Key Fields:\n" + "\n".join(kv_lines))
        blocks.append("Representative Document Content:\n" + "\n".join(snippets[:28]))

        raw = self._generate(_SUMMARY_SYSTEM_PROMPT, "\n\n".join(blocks), max_new_tokens=max_new_tokens)
        abstained = (not raw) or (_ABSTAIN_TOKEN in raw.upper())
        return GeneratedQAAnswer(
            text="" if abstained else raw,
            abstained=abstained,
            latency_ms=(perf_counter() - t0) * 1000.0,
            model_name=self.model_name,
        )
