from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from trustdoc.preprocessing.quality import compute_image_quality
from trustdoc.schemas.document import (
    BoundingBox,
    DocumentQualityMetrics,
    OCRDocumentResult,
    OCRLine,
)


def quad_to_bbox(
    quad: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> BoundingBox | None:
    """Convert a 4-point OCR polygon into a clamped axis-aligned BoundingBox."""
    if len(quad) < 4:
        return None

    xs = [float(point[0]) for point in quad]
    ys = [float(point[1]) for point in quad]

    x1 = max(0, min(width - 1, int(np.floor(min(xs)))))
    y1 = max(0, min(height - 1, int(np.floor(min(ys)))))
    x2 = max(1, min(width, int(np.ceil(max(xs)))))
    y2 = max(1, min(height, int(np.ceil(max(ys)))))

    if x1 >= x2 or y1 >= y2:
        return None

    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def sort_reading_order(
    lines: Sequence[OCRLine],
    y_tolerance: float = 10.0,
) -> list[OCRLine]:
    """Order OCR lines top-to-bottom (grouping nearby rows) and left-to-right."""
    if not lines:
        return []

    by_y = sorted(lines, key=lambda line: (line.box.y1, line.box.x1))
    rows: list[list[OCRLine]] = []

    for line in by_y:
        if not rows:
            rows.append([line])
            continue

        row_anchor_y = float(np.mean([item.box.center[1] for item in rows[-1]]))
        if abs(line.box.center[1] - row_anchor_y) <= y_tolerance:
            rows[-1].append(line)
        else:
            rows.append([line])

    ordered: list[OCRLine] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: (item.box.x1, item.box.y1)))
    return ordered


def summarize_ocr_confidence(
    lines: Sequence[OCRLine],
    low_conf_threshold: float = 0.7,
) -> dict[str, float | int]:
    """Compute aggregate OCR confidence statistics across detected lines."""
    if not lines:
        return {
            "ocr_line_count": 0,
            "mean_ocr_confidence": 0.0,
            "min_ocr_confidence": 0.0,
            "low_conf_ratio": 1.0,
        }

    confs = np.asarray([line.confidence for line in lines], dtype=np.float64)
    return {
        "ocr_line_count": len(lines),
        "mean_ocr_confidence": float(np.mean(confs)),
        "min_ocr_confidence": float(np.min(confs)),
        "low_conf_ratio": float(np.mean(confs < low_conf_threshold)),
    }


class RapidOCRExtractor:
    """Self-contained RapidOCR document extractor with image quality profiling."""

    def __init__(
        self,
        low_conf_threshold: float = 0.7,
        y_tolerance: float = 10.0,
        max_side_len: int = 1600,
        ocr_callable: Callable[[Any], tuple[list[Any] | None, Any]] | None = None,
    ):
        self.low_conf_threshold = low_conf_threshold
        self.y_tolerance = y_tolerance
        self.max_side_len = max_side_len
        self._engine = ocr_callable

    @property
    def engine(self) -> Callable[[Any], tuple[list[Any] | None, Any]]:
        if self._engine is None:
            self._engine = RapidOCR()
        return self._engine

    def extract(
        self,
        source: Path | str | Image.Image | np.ndarray,
        document_id: str,
    ) -> OCRDocumentResult:
        """Run OCR and compute document quality metrics for a single page."""
        img_input: str | np.ndarray
        if isinstance(source, (str, Path)):
            img_input = str(source)
            with Image.open(source) as img:
                width, height = img.size
            quality_source: Path | str | Image.Image | np.ndarray = source
        elif isinstance(source, Image.Image):
            width, height = source.size
            img_input = np.asarray(source.convert("RGB"))
            quality_source = img_input
        else:
            arr = np.asarray(source)
            if arr.ndim not in (2, 3):
                raise ValueError(f"Unsupported image shape: {arr.shape}")
            height, width = arr.shape[:2]
            img_input = arr
            quality_source = arr

        img_quality = compute_image_quality(quality_source)

        # Downscale oversized high-DPI images before ONNX OCR and rescale boxes back
        scale_factor = 1.0
        ocr_input: str | np.ndarray = img_input
        if max(width, height) > self.max_side_len and self.max_side_len > 0:
            scale_factor = self.max_side_len / float(max(width, height))
            resized_w = max(1, round(width * scale_factor))
            resized_h = max(1, round(height * scale_factor))
            if isinstance(source, (str, Path)):
                with Image.open(source) as src_img:
                    ocr_input = np.asarray(
                        src_img.convert("RGB").resize((resized_w, resized_h), Image.Resampling.BILINEAR)
                    )
            elif isinstance(source, Image.Image):
                ocr_input = np.asarray(
                    source.convert("RGB").resize((resized_w, resized_h), Image.Resampling.BILINEAR)
                )
            else:
                ocr_input = np.asarray(
                    Image.fromarray(np.asarray(img_input)).resize(
                        (resized_w, resized_h), Image.Resampling.BILINEAR
                    )
                )

        start = perf_counter()
        raw_results, _ = self.engine(ocr_input)
        runtime = perf_counter() - start

        inv_scale = 1.0 / scale_factor
        parsed: list[OCRLine] = []
        for item in raw_results or []:
            quad, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            if scale_factor != 1.0:
                quad = [[float(pt[0]) * inv_scale, float(pt[1]) * inv_scale] for pt in quad]
            bbox = quad_to_bbox(quad, width, height)
            if bbox is None:
                continue
            parsed.append(
                OCRLine(
                    text=text,
                    box=bbox,
                    confidence=float(np.clip(conf, 0.0, 1.0)),
                )
            )

        ordered = sort_reading_order(parsed, y_tolerance=self.y_tolerance)
        ocr_stats = summarize_ocr_confidence(
            ordered,
            low_conf_threshold=self.low_conf_threshold,
        )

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

        return OCRDocumentResult(
            document_id=document_id,
            width=width,
            height=height,
            lines=ordered,
            quality=quality,
            runtime_seconds=runtime,
        )
