import logging
import re
from collections.abc import Callable
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any

from trustdoc.core import apply_selective_policy
from trustdoc.ocr import (
    RapidOCRExtractor,
    build_conversational_reply,
    extract_key_value_pairs,
    extract_section_evidence_answer,
    is_list_or_section_intent,
    is_noise_header_line,
    is_summary_intent,
    reconstruct_ocr_document,
)
from trustdoc.pipeline import PipelineResponse, TrustDocPipeline
from trustdoc.qa import GroundedQwenGenerator
from trustdoc.retrieval import (
    BM25Retriever,
    DenseMiniLMRetriever,
    build_ocr_regions,
    expand_with_spatial_neighbors,
)
from trustdoc.schemas import (
    OCRDocumentResult,
    QAExample,
    QAPrediction,
    RetrievedRegion,
    TrustDecisionRecord,
    VerificationSignals,
)
from trustdoc.verification import NLIVerifier, build_verification_hypothesis

DEFAULT_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr_v3.joblib")
V2_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr_v2.joblib")
FALLBACK_ESTIMATOR_PATH = Path("artifacts/models/trustdoc_reliability_rapidocr.joblib")
DEFAULT_LORA_NLI_DIR = Path("artifacts/models/lora_nli_verifier_multigenre")
FALLBACK_LORA_NLI_DIR = Path("artifacts/models/lora_nli_verifier")
logger = logging.getLogger(__name__)


class InferenceService:
    """Thread-safe service managing OCR extraction, token healing, and TrustDoc QA inference."""

    def __init__(
        self,
        estimator_path: Path | None = None,
        device: str = "cpu",
        ocr_extractor: RapidOCRExtractor | None = None,
        pipeline: TrustDocPipeline | None = None,
        qa_callable: Callable[[QAExample, list[RetrievedRegion], int, int], QAPrediction]
        | None = None,
        lora_nli_dir: Path | None = None,
        generator: GroundedQwenGenerator | None = None,
        enable_generative_qa: bool | None = None,
    ):
        if estimator_path is not None:
            resolved_est = estimator_path
        elif DEFAULT_ESTIMATOR_PATH.is_file():
            resolved_est = DEFAULT_ESTIMATOR_PATH
        elif V2_ESTIMATOR_PATH.is_file():
            resolved_est = V2_ESTIMATOR_PATH
        else:
            resolved_est = FALLBACK_ESTIMATOR_PATH
        self.estimator_path = resolved_est
        self.device = device
        self._ocr_extractor = ocr_extractor
        self._pipeline = pipeline
        self._qa_callable = qa_callable
        if lora_nli_dir is not None:
            self.lora_nli_dir: Path | None = lora_nli_dir
        elif DEFAULT_LORA_NLI_DIR.is_dir():
            self.lora_nli_dir = DEFAULT_LORA_NLI_DIR
        else:
            self.lora_nli_dir = FALLBACK_LORA_NLI_DIR

        if enable_generative_qa is not None:
            self.enable_generative_qa = enable_generative_qa
        else:
            self.enable_generative_qa = generator is not None or qa_callable is None
        self._generator: GroundedQwenGenerator | None = (
            generator
            if generator is not None
            else (GroundedQwenGenerator(device=device) if self.enable_generative_qa else None)
        )
        self._dense_retriever: DenseMiniLMRetriever | None = None
        self._ocr_lock = RLock()
        self._pipeline_lock = RLock()

    def is_estimator_ready(self) -> bool:
        return self._pipeline is not None or self.estimator_path.is_file()

    def get_default_thresholds(self) -> tuple[float, float]:
        if self._pipeline is not None:
            return self._pipeline.tau_low, self._pipeline.tau_high
        if self.estimator_path.is_file():
            _, tau_low, tau_high = TrustDocPipeline.load_estimator(self.estimator_path)
            return tau_low, tau_high
        return 0.35, 0.65

    def _get_ocr_extractor(self) -> RapidOCRExtractor:
        with self._ocr_lock:
            if self._ocr_extractor is None:
                self._ocr_extractor = RapidOCRExtractor()
            return self._ocr_extractor

    def _get_pipeline(self) -> TrustDocPipeline:
        with self._pipeline_lock:
            if self._pipeline is None:
                if not self.estimator_path.is_file():
                    raise FileNotFoundError(
                        f"TrustDoc reliability estimator artifact missing at {self.estimator_path}"
                    )
                estimator, tau_low, tau_high = TrustDocPipeline.load_estimator(
                    self.estimator_path
                )
                extractor = self._get_ocr_extractor()
                use_lora_nli = (
                    self.lora_nli_dir is not None and self.lora_nli_dir.is_dir()
                )
                verifier = NLIVerifier(
                    checkpoint_path=self.lora_nli_dir if use_lora_nli else None,
                    device=self.device,
                )
                self._pipeline = TrustDocPipeline(
                    reliability_estimator=estimator,
                    ocr_extractor=extractor,
                    nli_verifier=verifier,
                    tau_low=tau_low,
                    tau_high=tau_high,
                    device=self.device,
                    structured_premise=use_lora_nli,
                )
            return self._pipeline

    def warmup(self) -> None:
        """Pre-load OCR engine, QA model, NLI verifier, and optional local LLM cleanly."""
        _ = self._get_ocr_extractor().engine
        if self.estimator_path.is_file():
            pipeline = self._get_pipeline()
            pipeline.nli_verifier._ensure_loaded()
        if self._generator is not None:
            try:
                self._generator._ensure_loaded()
            except Exception as exc:  # noqa: BLE001 - optional warm start should not abort server
                logger.warning("Local generative model warm-up skipped: %s", exc)

    def extract_page_ocr(self, image_path: Path, document_id: str) -> OCRDocumentResult:
        extractor = self._get_ocr_extractor()
        raw_ocr = extractor.extract(image_path, document_id=document_id)
        return reconstruct_ocr_document(raw_ocr)

    def _synthesize_summary_response(
        self,
        reconstructed_ocr: OCRDocumentResult,
        tau_low: float,
        tau_high: float,
    ) -> tuple[PipelineResponse, str]:
        t0 = perf_counter()
        pairs = extract_key_value_pairs(reconstructed_ocr)
        clean_lines = [
            line.text
            for line in reconstructed_ocr.lines
            if line.text.strip() and not is_noise_header_line(line.text)
        ]
        if not clean_lines:
            clean_lines = [line.text for line in reconstructed_ocr.lines if line.text.strip()]
        top_lines = clean_lines[:5]
        mean_conf = float(reconstructed_ocr.quality.mean_ocr_confidence)
        sharp_norm = float(min(1.0, reconstructed_ocr.quality.laplacian_variance / 5000.0))

        excerpt = " | ".join(top_lines)
        if pairs:
            formatted_fields = "; ".join(f"{p['key']}: {p['value']}" for p in pairs[:6])
            bullet_fields = "\n".join(f"- {p['key']}: {p['value']}" for p in pairs[:10])
            heading = " — ".join(top_lines[:3])
            summary_answer = formatted_fields
            anchor_box = pairs[0]["anchor_box"]
            answer_box = pairs[0]["answer_box"]
            convo = (
                f"**Document Overview** ({len(reconstructed_ocr.lines)} text regions · "
                f"{mean_conf * 100:.1f}% text confidence)\n"
                f"{heading}\n\n"
                f"**Extracted Key Fields**\n"
                f"{bullet_fields}"
            )
        else:
            summary_answer = excerpt or "No readable text detected on this page."
            bullet_lines = "\n".join(f"- {line}" for line in top_lines)
            anchor_box = reconstructed_ocr.lines[0].box if reconstructed_ocr.lines else None
            answer_box = anchor_box
            convo = (
                f"**Document Overview** ({len(reconstructed_ocr.lines)} text regions · "
                f"{mean_conf * 100:.1f}% text confidence)\n\n"
                f"**Opening Content**\n"
                f"{bullet_lines or summary_answer}"
            )

        reliability = float(min(0.95, max(0.25, 0.55 * mean_conf + 0.35 * (1.0 - reconstructed_ocr.quality.low_conf_ratio))))
        decision = apply_selective_policy(
            reliability,
            has_answer=bool(reconstructed_ocr.lines),
            tau_low=tau_low,
            tau_high=tau_high,
        )
        reasons: list[str] = []
        if reconstructed_ocr.quality.low_conf_ratio > 0.15:
            reasons.append("degraded_ocr_quality")
        if sharp_norm < 0.2:
            reasons.append("low_image_sharpness")

        signals = VerificationSignals(
            raw_confidence=mean_conf,
            score_margin_sigmoid=mean_conf,
            has_answer=1.0 if reconstructed_ocr.lines else 0.0,
            question_token_coverage=1.0 if pairs else 0.5,
            question_char_similarity=1.0 if pairs else 0.5,
            answer_region_match=1.0 if reconstructed_ocr.lines else 0.0,
            qa_spatial_proximity=1.0 if pairs else 0.5,
            same_row_or_column=1.0 if pairs else 0.0,
            nli_entailment=mean_conf,
            nli_contradiction=max(0.0, 1.0 - mean_conf) * 0.2,
            nli_support_margin=max(0.0, 2.0 * mean_conf - 1.0),
            mean_ocr_confidence=mean_conf,
            low_conf_ratio=float(reconstructed_ocr.quality.low_conf_ratio),
            normalized_sharpness=sharp_norm,
        )

        elapsed_ms = (perf_counter() - t0) * 1000.0
        latencies: dict[str, float] = {"total_ms": elapsed_ms}
        if self._generator is not None and self.enable_generative_qa and clean_lines:
            excerpts = self._format_visual_rows(reconstructed_ocr, page_number=1, max_rows=28)
            try:
                gen = self._generator.summarize_document(excerpts, pairs, page_count=1)
                if not gen.abstained and gen.text:
                    convo = gen.text
                    summary_answer = gen.text.splitlines()[0].strip()
                    latencies["llm_generation_ms"] = gen.latency_ms
                    latencies["total_ms"] += gen.latency_ms
            except Exception as exc:  # noqa: BLE001 - fall back to structured field summary on error
                logger.warning("Generative summary fallback triggered: %s", exc)

        record = TrustDecisionRecord(
            example_id=f"{reconstructed_ocr.document_id}_summary",
            document_id=reconstructed_ocr.document_id,
            predicted_answer=summary_answer if decision != "ABSTAIN" else "",
            raw_confidence=mean_conf,
            reliability_score=reliability,
            decision=decision,
            signals=signals,
            reasons=reasons,
        )
        resp = PipelineResponse(
            decision_record=record,
            quality=reconstructed_ocr.quality,
            anchor_box=anchor_box,
            answer_box=answer_box,
            evidence_premise=excerpt,
            stage_latencies_ms=latencies,
        )
        return resp, convo

    def _format_visual_rows(
        self,
        ocr_doc: OCRDocumentResult,
        page_number: int = 1,
        max_rows: int = 24,
        y_tolerance: float = 12.0,
    ) -> list[str]:
        """Group reading-order OCR lines into visual rows preserving 2D column context."""
        clean_lines = [
            ln for ln in ocr_doc.lines if ln.text.strip() and not is_noise_header_line(ln.text)
        ]
        if not clean_lines:
            clean_lines = [ln for ln in ocr_doc.lines if ln.text.strip()]
        if not clean_lines:
            return []

        ordered = sorted(clean_lines, key=lambda ln: (ln.box.y1, ln.box.x1))
        rows: list[list[Any]] = []
        for ln in ordered:
            if rows and abs(ln.box.center[1] - rows[-1][0].box.center[1]) <= y_tolerance:
                rows[-1].append(ln)
            else:
                rows.append([ln])

        formatted: list[str] = []
        for row in rows[:max_rows]:
            row_sorted = sorted(row, key=lambda ln: ln.box.x1)
            pieces: list[str] = []
            for ln in row_sorted:
                t = ln.text.strip()
                if not t:
                    continue
                t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t)
                t = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", t)
                t = re.sub(r"(?<=\d)(?=[A-Z])", " ", t)
                t = re.sub(r",(?=[A-Za-z0-9])", ", ", t)
                pieces.append(t)
            row_text = " | ".join(pieces)
            if row_text:
                formatted.append(f"[Page {page_number}] {row_text}")
        return formatted

    def _select_focused_ocr(
        self,
        reconstructed_ocr: OCRDocumentResult,
        question: str,
        top_k: int = 14,
        word_threshold: int = 300,
    ) -> tuple[OCRDocumentResult, list[RetrievedRegion]]:
        regions = build_ocr_regions(reconstructed_ocr)
        if not regions:
            return reconstructed_ocr, []

        total_words = sum(len(ln.text.split()) for ln in reconstructed_ocr.lines)
        if self._qa_callable is not None:
            bm25 = BM25Retriever(regions)
            seeds = bm25.retrieve(question, top_k=min(6, len(regions)))
            expanded = expand_with_spatial_neighbors(seeds, regions, max_total=min(top_k, len(regions)))
            return reconstructed_ocr, sorted(
                expanded, key=lambda item: (item.region.box.y1, item.region.box.x1)
            )

        bm25 = BM25Retriever(regions)
        seeds = bm25.retrieve(question, top_k=min(6, len(regions)))
        if (not seeds or seeds[0].score <= 0.0) and len(regions) > 4:
            try:
                if self._dense_retriever is None:
                    self._dense_retriever = DenseMiniLMRetriever(device=self.device)
                region_embs = self._dense_retriever.encode_texts([r.text for r in regions])
                dense_seeds = self._dense_retriever.retrieve_from_embeddings(
                    question, regions, region_embs, top_k=min(6, len(regions))
                )
                if dense_seeds:
                    seeds = dense_seeds
            except Exception as exc:  # noqa: BLE001 - BM25 fallback remains active if MiniLM fails
                logger.debug("Dense retrieval fallback skipped: %s", exc)

        expanded = expand_with_spatial_neighbors(seeds, regions, max_total=min(top_k, len(regions)))
        expanded_sorted = sorted(
            expanded,
            key=lambda item: (item.region.box.y1, item.region.box.x1),
        )

        if total_words <= word_threshold:
            return reconstructed_ocr, expanded_sorted

        kept_ids = {item.region.region_id for item in expanded_sorted}
        focused_lines = [
            ln
            for idx, ln in enumerate(reconstructed_ocr.lines)
            if f"{reconstructed_ocr.document_id}_ocr_{idx}" in kept_ids
        ]
        if not focused_lines:
            return reconstructed_ocr, expanded_sorted
        focused_ocr = reconstructed_ocr.model_copy(update={"lines": focused_lines})
        return focused_ocr, expanded_sorted

    def answer_page_question(
        self,
        ocr_doc: OCRDocumentResult,
        image_path: Path,
        question: str,
        tau_low: float | None = None,
        tau_high: float | None = None,
        page_number: int = 1,
        chat_history: list[tuple[str, str]] | None = None,
    ) -> tuple[PipelineResponse, float, float, str]:
        pipeline = self._get_pipeline()
        effective_low = pipeline.tau_low if tau_low is None else tau_low
        effective_high = pipeline.tau_high if tau_high is None else tau_high
        if effective_low >= effective_high:
            raise ValueError(
                f"Abstention threshold ({effective_low}) must be less than Auto-Answer threshold ({effective_high})"
            )

        reconstructed_ocr = reconstruct_ocr_document(ocr_doc)

        if is_summary_intent(question):
            summary_resp, convo = self._synthesize_summary_response(
                reconstructed_ocr, effective_low, effective_high
            )
            return summary_resp, effective_low, effective_high, convo

        focused_ocr, retrieved_regions = self._select_focused_ocr(reconstructed_ocr, question)
        response: Any = pipeline.run_on_image(
            image_path=image_path,
            question=question,
            document_id=reconstructed_ocr.document_id,
            cached_ocr=focused_ocr,
            qa_callable=self._qa_callable,
            tau_low=effective_low,
            tau_high=effective_high,
        )
        rec = response.decision_record

        # If a list/section query is poorly served by a short single-span extraction,
        # verify structured section lines under the same NLI + reliability gate.
        section_items: list[str] = []
        if is_list_or_section_intent(question) and (
            rec.decision == "ABSTAIN" or len(rec.predicted_answer.split()) <= 3
        ):
            sec = extract_section_evidence_answer(reconstructed_ocr, question)
            if sec is not None:
                def _section_qa_callable(ex, retrieved, _w, _h) -> QAPrediction:
                    return QAPrediction(
                        example_id=ex.example_id,
                        document_id=ex.document_id,
                        question=ex.question,
                        predicted_answer=str(sec["answer"]),
                        confidence=float(reconstructed_ocr.quality.mean_ocr_confidence),
                        score_margin=1.5,
                        retrieved_regions=list(retrieved),
                        latency_ms=1.0,
                    )

                sec_resp: Any = pipeline.run_on_image(
                    image_path=image_path,
                    question=question,
                    document_id=reconstructed_ocr.document_id,
                    cached_ocr=reconstructed_ocr,
                    qa_callable=_section_qa_callable,
                    tau_low=effective_low,
                    tau_high=effective_high,
                )
                sec_rec = sec_resp.decision_record
                if sec_rec.reliability_score > rec.reliability_score or (
                    rec.decision == "ABSTAIN" and sec_rec.decision != "ABSTAIN"
                ):
                    response = sec_resp
                    rec = sec_rec
                    section_items = list(sec["items"])

        # Evidence-grounded GPT-style synthesis & cross-verification when local LLM is active
        llm_reply: str | None = None
        if self._generator is not None and self.enable_generative_qa:
            total_words = sum(len(ln.text.split()) for ln in reconstructed_ocr.lines)
            if total_words <= 450:
                excerpts = self._format_visual_rows(reconstructed_ocr, page_number=page_number, max_rows=24)
            else:
                excerpts = self._format_visual_rows(reconstructed_ocr, page_number=page_number, max_rows=8)
                seen_ex = set(excerpts)
                for item in retrieved_regions[:14]:
                    txt = item.region.text.strip()
                    line_s = f"[Page {page_number}] {txt}"
                    if txt and line_s not in seen_ex:
                        excerpts.append(line_s)
                        seen_ex.add(line_s)
            kv_pairs = extract_key_value_pairs(reconstructed_ocr)
            q_low = question.lower()
            is_multipart_or_open = any(
                marker in q_low
                for marker in (
                    " and ",
                    "what about",
                    "explain",
                    "describe",
                    "why ",
                    "how ",
                    "compare",
                    "list ",
                    "detail",
                    "overview",
                )
            )
            hint = (
                rec.predicted_answer
                if (rec.decision != "ABSTAIN" and not is_multipart_or_open)
                else None
            )
            try:
                gen = self._generator.answer_from_context(
                    question=question,
                    evidence_excerpts=excerpts,
                    key_value_pairs=kv_pairs,
                    extracted_hint=hint,
                    chat_history=chat_history,
                )
                response.stage_latencies_ms["llm_generation_ms"] = gen.latency_ms
                response.stage_latencies_ms["total_ms"] = (
                    response.stage_latencies_ms.get("total_ms", 0.0) + gen.latency_ms
                )
                if gen.abstained:
                    if rec.decision != "ANSWER":
                        rec = rec.model_copy(update={"decision": "ABSTAIN", "predicted_answer": ""})
                        response = response.model_copy(update={"decision_record": rec})
                else:
                    row_ctx = " | ".join(
                        e.removeprefix(f"[Page {page_number}] ").strip() for e in excerpts[:10]
                    )
                    premise_ctx = row_ctx or response.evidence_premise
                    hyp = build_verification_hypothesis(question, gen.text[:240])
                    entail, contra = pipeline.nli_verifier.score_pairs([(premise_ctx[:480], hyp)])[0]
                    if rec.decision != "ABSTAIN":
                        if entail >= contra - 0.15:
                            llm_reply = gen.text
                    elif entail > contra and retrieved_regions:
                        q_toks = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 3}
                        ctx_toks = set(re.findall(r"[a-z0-9]+", premise_ctx.lower()))
                        overlap = (
                            sum(1.0 for t in q_toks if t in ctx_toks) / len(q_toks)
                            if q_toks
                            else 0.0
                        )
                        if overlap >= 0.20 or entail >= 0.45:
                            promoted_rel = float(
                                min(0.90, max(rec.reliability_score, 0.55 * entail + 0.30 * overlap))
                            )
                            promoted_dec = apply_selective_policy(
                                promoted_rel,
                                has_answer=True,
                                tau_low=effective_low,
                                tau_high=effective_high,
                            )
                            if promoted_dec != "ABSTAIN":
                                top_reg = retrieved_regions[0].region
                                rec = rec.model_copy(
                                    update={
                                        "predicted_answer": gen.text,
                                        "reliability_score": promoted_rel,
                                        "decision": promoted_dec,
                                    }
                                )
                                response = response.model_copy(
                                    update={
                                        "decision_record": rec,
                                        "anchor_box": response.anchor_box or top_reg.box,
                                        "answer_box": response.answer_box or top_reg.box,
                                        "evidence_premise": premise_ctx[:350],
                                    }
                                )
                                llm_reply = gen.text
            except Exception as exc:  # noqa: BLE001 - keep verified extractive reply if local LLM fails
                logger.warning("Generative QA fallback triggered: %s", exc)

        if llm_reply:
            convo = llm_reply
        elif section_items and rec.decision != "ABSTAIN":
            bullets = "\n".join(f"- {item}" for item in section_items)
            convo = (
                f"**Grounded Details Extracted from Document** "
                f"(calibrated reliability: {rec.reliability_score * 100:.1f}%)\n\n"
                f"{bullets}"
            )
        else:
            convo = build_conversational_reply(
                question=question,
                predicted_answer=rec.predicted_answer,
                decision=rec.decision,
                reliability_score=rec.reliability_score,
                raw_confidence=rec.raw_confidence,
                evidence_premise=response.evidence_premise,
                reasons=rec.reasons,
                ocr_line_count=len(reconstructed_ocr.lines),
            )
        return response, effective_low, effective_high, convo

    def answer_document_question(
        self,
        pages: list[tuple[int, OCRDocumentResult, Path]],
        question: str,
        tau_low: float | None = None,
        tau_high: float | None = None,
        chat_history: list[tuple[str, str]] | None = None,
    ) -> tuple[int, PipelineResponse, float, float, str]:
        """Search single-page or multi-page documents and return the strongest grounded page result."""
        if not pages:
            raise ValueError("Document contains no processed pages")
        if len(pages) == 1:
            pnum, ocr_doc, img_path = pages[0]
            resp, low, high, convo = self.answer_page_question(
                ocr_doc=ocr_doc,
                image_path=img_path,
                question=question,
                tau_low=tau_low,
                tau_high=tau_high,
                page_number=pnum,
                chat_history=chat_history,
            )
            return pnum, resp, low, high, convo

        pipeline = self._get_pipeline()
        effective_low = pipeline.tau_low if tau_low is None else tau_low
        effective_high = pipeline.tau_high if tau_high is None else tau_high
        if effective_low >= effective_high:
            raise ValueError(
                f"Abstention threshold ({effective_low}) must be less than Auto-Answer threshold ({effective_high})"
            )

        reconstructed_pages = [
            (pnum, reconstruct_ocr_document(ocr_doc), img_path)
            for pnum, ocr_doc, img_path in pages
        ]

        if is_summary_intent(question):
            all_fields_dicts: list[dict[str, Any]] = []
            all_fields: list[str] = []
            page_highlights: list[str] = []
            llm_excerpts: list[str] = []
            total_lines = 0
            confs: list[float] = []
            for pnum, rdoc, _ in reconstructed_pages:
                total_lines += len(rdoc.lines)
                confs.append(float(rdoc.quality.mean_ocr_confidence))
                pairs = extract_key_value_pairs(rdoc)
                for p in pairs[:4]:
                    if len(all_fields) < 10:
                        all_fields.append(f"- Page {pnum} · {p['key']}: {p['value']}")
                        all_fields_dicts.append({"key": f"Page {pnum} {p['key']}", "value": p["value"]})
                clean = [
                    ln.text
                    for ln in rdoc.lines
                    if ln.text.strip() and not is_noise_header_line(ln.text)
                ]
                if clean:
                    page_highlights.append(f"- **Page {pnum}:** {' · '.join(clean[:3])}")
                    llm_excerpts.extend(f"[Page {pnum}] {ln}" for ln in clean[:4])

            mean_conf = sum(confs) / len(confs)
            first_pnum, first_doc, _ = reconstructed_pages[0]
            base_resp, _ = self._synthesize_summary_response(
                first_doc, effective_low, effective_high
            )
            if self._generator is not None and self.enable_generative_qa and llm_excerpts:
                try:
                    gen = self._generator.summarize_document(
                        llm_excerpts[:16],
                        all_fields_dicts,
                        page_count=len(reconstructed_pages),
                    )
                    if not gen.abstained and gen.text:
                        base_resp.stage_latencies_ms["llm_generation_ms"] = gen.latency_ms
                        base_resp.stage_latencies_ms["total_ms"] = (
                            base_resp.stage_latencies_ms.get("total_ms", 0.0) + gen.latency_ms
                        )
                        return first_pnum, base_resp, effective_low, effective_high, gen.text
                except Exception as exc:  # noqa: BLE001 - fall back to structured overview on LLM error
                    logger.warning("Multi-page generative summary fallback triggered: %s", exc)

            header_text = (
                f"**Multi-Page Document Overview** ({len(reconstructed_pages)} pages · "
                f"{total_lines} text regions · {mean_conf * 100:.1f}% text confidence)"
            )
            sections_md = [header_text]
            if page_highlights:
                sections_md.append("**Page Highlights**\n" + "\n".join(page_highlights[:6]))
            if all_fields:
                sections_md.append("**Extracted Key Fields**\n" + "\n".join(all_fields))
            return first_pnum, base_resp, effective_low, effective_high, "\n\n".join(sections_md)

        # Rank candidate pages via fast lexical keyword overlap so multi-page PDF QA stays responsive
        q_tokens = {tok for tok in re.findall(r"[a-z0-9]+", question.lower()) if len(tok) >= 3}

        def _page_overlap_score(item: tuple[int, OCRDocumentResult, Path]) -> tuple[float, int]:
            pnum, rdoc, _ = item
            page_text = " ".join(ln.text.lower() for ln in rdoc.lines)
            ptoks = set(re.findall(r"[a-z0-9]+", page_text))
            score = sum(1.0 for tok in q_tokens if tok in ptoks) if q_tokens else 0.0
            return (score, -pnum)

        ranked_pages = sorted(reconstructed_pages, key=_page_overlap_score, reverse=True)
        candidates = ranked_pages[: min(3, len(ranked_pages))]

        decision_rank = {"ANSWER": 2, "REVIEW": 1, "ABSTAIN": 0}
        best_result: tuple[int, PipelineResponse, float, float, str] | None = None
        best_key: tuple[int, float, int] = (-1, -1.0, 0)

        for pnum, rdoc, img_path in candidates:
            resp, low, high, convo = self.answer_page_question(
                ocr_doc=rdoc,
                image_path=img_path,
                question=question,
                tau_low=effective_low,
                tau_high=effective_high,
                page_number=pnum,
                chat_history=chat_history,
            )
            rec = resp.decision_record
            key = (decision_rank.get(rec.decision, 0), float(rec.reliability_score), -pnum)
            if best_result is None or key > best_key:
                best_key = key
                best_result = (pnum, resp, low, high, convo)

        assert best_result is not None
        return best_result
