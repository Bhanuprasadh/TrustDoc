import json
from collections import Counter, defaultdict
from pathlib import Path

INPUT = Path("artifacts/metrics/funsd_validation.json")
OUTPUT = Path("artifacts/metrics/funsd_issue_analysis.json")


def classify_issue(issue: str) -> str:
    issue = issue.lower()

    categories = {
        "duplicate entity": "duplicate_entity_id",
        "invalid label": "invalid_label",
        "invalid word bounding box": "invalid_word_box",
        "invalid bounding box": "invalid_entity_box",
        "empty text": "empty_text",
        "malformed relation": "malformed_relation",
        "broken relation": "broken_relation",
    }

    for pattern, category in categories.items():
        if pattern in issue:
            return category

    return "unknown"


def main():
    report = json.loads(INPUT.read_text(encoding="utf-8"))

    counts = Counter()
    documents = defaultdict(set)
    examples = defaultdict(list)

    for document in report["details"]:
        document_id = document["document_id"]

        for issue in document["issues"]:
            category = classify_issue(issue)

            counts[category] += 1
            documents[category].add(document_id)

            if len(examples[category]) < 3:
                examples[category].append(
                    {
                        "document_id": document_id,
                        "issue": issue,
                    }
                )

    summary = {}

    print("===== ANNOTATION ISSUE ANALYSIS =====")

    for category, count in counts.most_common():
        summary[category] = {
            "count": count,
            "affected_documents": len(documents[category]),
            "examples": examples[category],
        }

        print(f"\nCategory: {category}")
        print(f"Occurrences: {count}")
        print(f"Documents: {len(documents[category])}")

        for example in examples[category]:
            print(f"  {example}")

    assert sum(counts.values()) == report["total_issues"]

    OUTPUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\nTotal issues: {sum(counts.values())}")
    print(f"Analysis saved: {OUTPUT}")


if __name__ == "__main__":
    main()
