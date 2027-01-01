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
        rect_count = textpage.count_rects()
        if rect_count <= 0:
            return None

        parsed: list[OCRLine] = []
        total_chars = 0
        for idx in range(rect_count):
            left, bottom, right, top = textpage.get_rect(idx)
            raw_text = textpage.get_text_bounded(left, bottom, right, top)
            healed = heal_ocr_text(raw_text)
            if not healed:
                continue

            x1 = max(0, min(width - 1, int(np.floor(left * width / width_pt))))
            y1 = max(0, min(height - 1, int(np.floor((height_pt - top) * height / height_pt))))
            x2 = max(1, min(width, int(np.ceil(right * width / width_pt))))
            y2 = max(1, min(height, int(np.ceil((height_pt - bottom) * height / height_pt))))
            if x1 >= x2 or y1 >= y2:
                continue

            total_chars += len(healed.replace(" ", ""))
            parsed.append(
                OCRLine(
                    text=healed,
                    box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    confidence=1.0,
                )
            )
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
