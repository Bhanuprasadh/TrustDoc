from collections.abc import Sequence

import numpy as np

from trustdoc.datasets.funsd import FUNSDDocument
from trustdoc.schemas.document import BoundingBox, OCRDocumentResult
from trustdoc.schemas.qa import DocumentRegion, RetrievedRegion


def build_oracle_regions(document: FUNSDDocument) -> list[DocumentRegion]:
    """Create reading-order DocumentRegions from non-empty FUNSD ground-truth entities."""
    ordered = sorted(
        enumerate(document.entities),
        key=lambda item: (item[1]["box"][1], item[1]["box"][0], item[0]),
    )
    regions: list[DocumentRegion] = []
    for _, entity in ordered:
        text = str(entity.get("text", "")).strip()
        if not text:
            continue
        x1, y1, x2, y2 = entity["box"]
        regions.append(
            DocumentRegion(
                region_id=f"{document.document_id}_ent_{entity['id']}",
                document_id=document.document_id,
                text=text,
                box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                source="oracle",
                ocr_confidence=1.0,
            )
        )
    return regions


def build_ocr_regions(ocr_doc: OCRDocumentResult) -> list[DocumentRegion]:
    """Create DocumentRegions from cached RapidOCR lines."""
    regions: list[DocumentRegion] = []
    for idx, line in enumerate(ocr_doc.lines):
        text = line.text.strip()
        if not text:
            continue
        regions.append(
            DocumentRegion(
                region_id=f"{ocr_doc.document_id}_ocr_{idx}",
                document_id=ocr_doc.document_id,
                text=text,
                box=line.box,
                source="ocr",
                ocr_confidence=line.confidence,
            )
        )
    return regions


def _spatial_distance(a: BoundingBox, b: BoundingBox) -> float:
    """Directional form distance favoring neighbors to the right or below `a`."""
    ax, ay = a.center
    bx, by = b.center
    dx = bx - ax
    dy = by - ay
    # Slight penalty for regions above or far to the left of an anchor label.
    if dy < -20.0:
        dy *= 2.0
    if dx < -40.0:
        dx *= 1.5
    return float(np.hypot(dx, dy))


def expand_with_spatial_neighbors(
    seed_regions: Sequence[RetrievedRegion],
    all_regions: Sequence[DocumentRegion],
    max_total: int = 5,
    neighbors_per_seed: int = 2,
    max_distance_px: float = 350.0,
) -> list[RetrievedRegion]:
    """Expand retrieved anchor regions with spatially adjacent regions on the page."""
    selected: dict[str, RetrievedRegion] = {}
    for item in seed_regions:
        selected[item.region.region_id] = item
        if len(selected) >= max_total:
            break

    for item in seed_regions:
        if len(selected) >= max_total:
            break
        candidates: list[tuple[float, DocumentRegion]] = []
        for region in all_regions:
            if region.region_id in selected:
                continue
            dist = _spatial_distance(item.region.box, region.box)
            if dist <= max_distance_px:
                candidates.append((dist, region))
        candidates.sort(key=lambda pair: pair[0])

        for dist, neighbor in candidates[:neighbors_per_seed]:
            if len(selected) >= max_total:
                break
            decay = max(0.1, 1.0 - (dist / max_distance_px))
            selected[neighbor.region_id] = RetrievedRegion(
                region=neighbor,
                score=float(item.score * 0.85 * decay),
                rank=len(selected) + 1,
            )

    ranked = list(selected.values())[:max_total]
    return [
        RetrievedRegion(region=item.region, score=item.score, rank=idx)
        for idx, item in enumerate(ranked, start=1)
    ]


def format_evidence_context(retrieved: Sequence[RetrievedRegion]) -> str:
    """Order selected evidence regions in top-to-bottom reading order for QA."""
    ordered = sorted(
        retrieved,
        key=lambda item: (item.region.box.y1, item.region.box.x1),
    )
    return " ".join(item.region.text.strip() for item in ordered if item.region.text.strip())
