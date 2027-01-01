import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.ocr import RapidOCRExtractor, evaluate_ocr_against_funsd

CONFIG = Path("configs/experiments/funsd_ocr_extraction.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and evaluate OCR on FUNSD.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_root = Path(config["dataset"]["raw_path"])
    splits = json.loads(Path(config["dataset"]["split_config"]).read_text(encoding="utf-8"))

    cache_dir = Path(config["output"]["cache_directory"])
    artifact_dir = Path(config["output"]["artifact_directory"])
    figures_dir = artifact_dir / "figures"
    cache_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset = FUNSDDataset(raw_root, split="train")
    docs_by_id = {doc.document_id: doc for doc in dataset}

    extractor = RapidOCRExtractor(
        low_conf_threshold=config["ocr"]["low_conf_threshold"],
        y_tolerance=config["ocr"]["y_tolerance"],
    )
    align_cfg = config["alignment"]

    summary: dict[str, dict[str, float | int]] = {}
    all_eval_rows: list[dict[str, float | int | str]] = []

    for split_name in config["dataset"]["splits_to_process"]:
        if split_name == "test":
            raise ValueError("Held-out test split must remain untouched during OCR development")

        doc_ids: list[str] = splits[split_name]
        cached_docs: list[dict] = []
        split_rows: list[dict[str, float | int | str]] = []

        for doc_id in doc_ids:
            funsd_doc = docs_by_id[doc_id]
            ocr_doc = extractor.extract(funsd_doc.image_path, document_id=doc_id)
            eval_row = evaluate_ocr_against_funsd(
                ocr_doc,
                funsd_doc,
                iou_threshold=align_cfg["iou_threshold"],
                ocr_cover_threshold=align_cfg["ocr_cover_threshold"],
            )
            row_with_meta: dict[str, float | int | str] = {
                "split": split_name,
                "document_id": doc_id,
                **eval_row,
                "low_conf_ratio": ocr_doc.quality.low_conf_ratio,
                "contrast_std": ocr_doc.quality.contrast_std,
                "foreground_ratio": ocr_doc.quality.foreground_ratio,
            }
            split_rows.append(row_with_meta)
            all_eval_rows.append(row_with_meta)
            cached_docs.append(ocr_doc.model_dump())

        (cache_dir / f"{split_name}.json").write_text(
            json.dumps(cached_docs, indent=2),
            encoding="utf-8",
        )

        df = pd.DataFrame(split_rows)
        summary[split_name] = {
            "documents": len(df),
            "total_non_empty_entities": int(df["non_empty_entities"].sum()),
            "total_matched_entities": int(df["matched_entities"].sum()),
            "mean_entity_detection_recall": float(df["entity_detection_recall"].mean()),
            "mean_entity_text_similarity": float(df["mean_text_similarity"].mean()),
            "mean_entity_exact_match": float(df["exact_match_rate"].mean()),
            "mean_best_iou": float(df["mean_best_iou"].mean()),
            "mean_document_text_similarity": float(df["document_text_similarity"].mean()),
            "mean_ocr_confidence": float(df["mean_ocr_confidence"].mean()),
            "mean_low_conf_ratio": float(df["low_conf_ratio"].mean()),
            "mean_laplacian_variance": float(df["laplacian_variance"].mean()),
            "total_runtime_seconds": float(df["runtime_seconds"].sum()),
            "mean_runtime_per_page_seconds": float(df["runtime_seconds"].mean()),
        }
        print(f"\n===== OCR SUMMARY ({split_name.upper()}) =====")
        print(json.dumps(summary[split_name], indent=2))

    eval_df = pd.DataFrame(all_eval_rows)
    eval_df.to_csv(artifact_dir / "per_document_ocr_eval.csv", index=False)
    (artifact_dir / "results.json").write_text(
        json.dumps({"experiment_id": config["experiment_id"], "splits": summary}, indent=2),
        encoding="utf-8",
    )

    val_df = eval_df.loc[eval_df["split"] == "validation"]
    if not val_df.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(val_df["mean_ocr_confidence"], val_df["mean_text_similarity"], alpha=0.8)
        ax.set_xlabel("Mean OCR Confidence")
        ax.set_ylabel("Mean Entity Text Similarity (ANLS)")
        ax.set_title("FUNSD Validation: OCR Confidence vs Entity Text Similarity")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures_dir / "ocr_confidence_vs_similarity.png", dpi=300)
        plt.close(fig)

    print(f"\nOCR cache saved: {cache_dir}")
    print(f"OCR evaluation artifacts saved: {artifact_dir}")


if __name__ == "__main__":
    main()
