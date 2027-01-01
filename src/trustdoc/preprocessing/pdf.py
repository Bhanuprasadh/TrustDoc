from pathlib import Path

import pypdfium2 as pdfium


def render_pdf_to_images(
    pdf_path: Path,
    output_dir: Path,
    scale: float = 2.0,
    max_pages: int = 20,
) -> list[Path]:
    """Render PDF pages into PNG images ordered by 1-based page number."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: list[Path] = []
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
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil().convert("RGB")
            page_path = output_dir / f"page_{index + 1}.png"
            pil_image.save(page_path, format="PNG")
            rendered_paths.append(page_path)
            bitmap.close()
            page.close()
    finally:
        document.close()

    return rendered_paths
