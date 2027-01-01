from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import numpy as np
import pypdfium2 as pdfium

from trustdoc.ocr.postprocess import sort_reading_order, summarize_ocr_confidence
from trustdoc.ocr.reconstruction import heal_ocr_text, reconstruct_ocr_document
from trustdoc.preprocessing.quality import compute_image_quality
from trustdoc.schemas.document import (
    BoundingBox,
    DocumentQualityMetrics,
    OCRDocumentResult,
    OCRLine,
)


def _extract_native_pdf_ocr(
    page: pdfium.PdfPage,
    rgb_array: np.ndarray,
    document_id: str,
    width: int,
    height: int,
    low_conf_threshold: float = 0.7,
    y_tolerance: float = 10.0,
) -> OCRDocumentResult | None:
    """Extract embedded PDF text and bounding boxes directly when a digital text layer exists."""
    t0 = perf_counter()
    width_pt, height_pt = page.get_size()
    if width_pt <= 0 or height_pt <= 0:
        return None

    textpage = page.get_textpage()
    try:
        char_count = textpage.count_chars()
        if char_count <= 0:
            return None

        raw_text = textpage.get_text_range(0, char_count)
        parsed: list[OCRLine] = []
        total_chars = 0

        cur_chars: list[str] = []
        cur_box: list[float] | None = None
        last_box: tuple[float, float, float, float] | None = None
        pending_space = False

        def _flush_segment() -> None:
            nonlocal cur_chars, cur_box, last_box, pending_space, total_chars
            text = heal_ocr_text("".join(cur_chars))
            if text and cur_box is not None and any(ch.isalnum() for ch in text):
                l_pt, b_pt, r_pt, t_pt = cur_box
                x1 = max(0, min(width - 1, int(np.floor(l_pt * width / width_pt))))
                y1 = max(0, min(height - 1, int(np.floor((height_pt - t_pt) * height / height_pt))))
                x2 = max(1, min(width, int(np.ceil(r_pt * width / width_pt))))
                y2 = max(1, min(height, int(np.ceil((height_pt - b_pt) * height / height_pt))))
                if x1 < x2 and y1 < y2:
                    total_chars += len(text.replace(" ", ""))
                    parsed.append(
                        OCRLine(
                            text=text,
                            box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                            confidence=1.0,
                        )
                    )
            cur_chars = []
            cur_box = None
            last_box = None
            pending_space = False

        for idx, ch in enumerate(raw_text):
            if ch in ("\r", "\n"):
                _flush_segment()
                continue
            if ch.isspace():
                if cur_chars:
                    pending_space = True
                continue

            cbox = textpage.get_charbox(idx, loose=True)
            c_left, c_bottom, c_right, c_top = cbox
            if c_right <= c_left or c_top <= c_bottom:
                cbox = textpage.get_charbox(idx, loose=False)
                c_left, c_bottom, c_right, c_top = cbox

            char_h = max(4.0, c_top - c_bottom)
            mid_y = 0.5 * (c_bottom + c_top)

            if cur_box is not None and last_box is not None:
                l_left, l_bottom, l_right, l_top = last_box
                last_h = max(4.0, l_top - l_bottom)
                last_mid_y = 0.5 * (l_bottom + l_top)
                max_h = max(char_h, last_h)

                line_shifted = abs(mid_y - last_mid_y) > max(4.0, 0.55 * max_h)
                wrapped_left = c_left < (l_left - max(4.0, 0.5 * last_h))
                column_gap = (c_left - l_right) > max(7.0, 0.75 * max_h)
                if line_shifted or wrapped_left or column_gap:
                    _flush_segment()

            if cur_box is None:
                cur_chars = [ch]
                cur_box = [c_left, c_bottom, c_right, c_top]
            else:
                if pending_space and cur_chars and not cur_chars[-1].isspace():
                    cur_chars.append(" ")
                cur_chars.append(ch)
                if c_right > c_left and c_top > c_bottom:
                    cur_box[0] = min(cur_box[0], c_left)
                    cur_box[1] = min(cur_box[1], c_bottom)
                    cur_box[2] = max(cur_box[2], c_right)
                    cur_box[3] = max(cur_box[3], c_top)

            if c_right > c_left and c_top > c_bottom:
                last_box = (c_left, c_bottom, c_right, c_top)
            pending_space = False

        _flush_segment()
    finally:
        textpage.close()

    # Fall back to visual OCR on scanned/image-only PDF pages with negligible embedded text
    if total_chars < 10 or not parsed:
        return None

    ordered = sort_reading_order(parsed, y_tolerance=y_tolerance)
    img_quality = compute_image_quality(rgb_array)
    ocr_stats = summarize_ocr_confidence(ordered, low_conf_threshold=low_conf_threshold)

    quality = DocumentQualityMetrics(
        width=int(img_quality["width"]),
        height=int(img_quality["height"]),
        laplacian_variance=float(img_quality["laplacian_variance"]),
        mean_intensity=float(img_quality["mean_intensity"]),
        contrast_std=float(img_quality["contrast_std"]),
        foreground_ratio=float(img_quality["foreground_ratio"]),
        ocr_line_count=int(ocr_stats["ocr_line_count"]),
        mean_ocr_confidence=float(ocr_stats["mean_ocr_confidence"]),
        min_ocr_confidence=float(ocr_stats["min_ocr_confidence"]),
        low_conf_ratio=float(ocr_stats["low_conf_ratio"]),
    )

    raw_doc = OCRDocumentResult(
        document_id=document_id,
        width=width,
        height=height,
        lines=ordered,
        quality=quality,
        runtime_seconds=perf_counter() - t0,
    )
    return reconstruct_ocr_document(raw_doc)


def iter_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    doc_id: str,
    scale: float = 1.5,
    max_pages: int = 20,
    max_side_len: float = 1600.0,
) -> Iterator[tuple[int, int, Path, OCRDocumentResult | None]]:
    """Yield (page_number, total_pages, png_path, native_ocr_or_none) lazily per PDF page."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(document)
        if total_pages == 0:
            raise ValueError("Uploaded PDF contains 0 pages")
        if total_pages > max_pages:
            raise ValueError(
                f"PDF has {total_pages} pages, exceeding the local limit of {max_pages} pages"
            )

        for index in range(total_pages):
            page = document[index]
            width_pt, height_pt = page.get_size()
            max_pt = max(float(width_pt), float(height_pt), 1.0)
            # Clamp render scale so wide/high-DPI PDFs stay fast and bounded in RAM
            effective_scale = min(scale, max_side_len / max_pt) if max_side_len > 0 else scale
            bitmap = page.render(scale=max(0.25, effective_scale))
            try:
                pil_image = bitmap.to_pil().convert("RGB")
                page_path = output_dir / f"page_{index + 1}.png"
                pil_image.save(page_path, format="PNG")
                width, height = pil_image.size
                rgb_arr = np.asarray(pil_image)
                native_ocr = _extract_native_pdf_ocr(
                    page=page,
                    rgb_array=rgb_arr,
                    document_id=f"{doc_id}_p{index + 1}",
                    width=width,
                    height=height,
                )
            finally:
                bitmap.close()
                page.close()
            yield index + 1, total_pages, page_path, native_ocr
    finally:
        document.close()


def extract_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    doc_id: str,
    scale: float = 1.5,
    max_pages: int = 20,
) -> list[tuple[Path, OCRDocumentResult | None]]:
    """Render PDF pages to PNG and extract native embedded text/boxes when available."""
    return [
        (page_path, native_ocr)
        for _, _, page_path, native_ocr in iter_pdf_pages(
            pdf_path=pdf_path,
            output_dir=output_dir,
            doc_id=doc_id,
            scale=scale,
            max_pages=max_pages,
        )
    ]


def render_pdf_to_images(
    pdf_path: Path,
    output_dir: Path,
    scale: float = 1.5,
    max_pages: int = 20,
) -> list[Path]:
    """Render PDF pages into PNG images ordered by 1-based page number."""
    return [
        path
        for path, _ in extract_pdf_pages(
            pdf_path=pdf_path,
            output_dir=output_dir,
            doc_id=pdf_path.stem,
            scale=scale,
            max_pages=max_pages,
        )
    ]
