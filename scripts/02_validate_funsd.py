import json
from pathlib import Path

from trustdoc.datasets.funsd import FUNSDDataset
from trustdoc.datasets.validation import validate_document

ROOT = Path("data/raw/funsd/dataset")
OUTPUT = Path("artifacts/metrics/funsd_validation.json")


def main():
    dataset = FUNSDDataset(ROOT, split="train")

    report = {
        "split": "train",
        "documents": len(dataset),
        "documents_with_issues": 0,
        "total_issues": 0,
        "details": [],
    }

    for document in dataset:
        issues = validate_document(document)

        if issues:
            report["documents_with_issues"] += 1
            report["total_issues"] += len(issues)

            report["details"].append(
                {
                    "document_id": document.document_id,
                    "issues": issues,
                }
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("===== ANNOTATION VALIDATION =====")
    print(f"Documents: {report['documents']}")
    print(f"Documents with issues: {report['documents_with_issues']}")
    print(f"Total issues: {report['total_issues']}")
    print(f"Report saved: {OUTPUT}")


if __name__ == "__main__":
    main()
