import json
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path("data/raw/funsd/dataset")
OUTPUT = Path("configs/datasets/funsd_splits.json")
SEED = 42


def main():
    train_ids = sorted(
        path.stem for path in (ROOT / "training_data" / "annotations").glob("*.json")
    )

    test_ids = sorted(
        path.stem for path in (ROOT / "testing_data" / "annotations").glob("*.json")
    )

    train, validation = train_test_split(
        train_ids,
        test_size=0.2,
        random_state=SEED,
        shuffle=True,
    )

    train = sorted(train)
    validation = sorted(validation)

    assert len(train) == 119
    assert len(validation) == 30
    assert len(test_ids) == 50

    assert not set(train) & set(validation)
    assert not set(train) & set(test_ids)
    assert not set(validation) & set(test_ids)

    assert set(train) | set(validation) == set(train_ids)

    splits = {
        "dataset": "FUNSD",
        "seed": SEED,
        "train": train,
        "validation": validation,
        "test": test_ids,
    }

    OUTPUT.write_text(
        json.dumps(splits, indent=2) + "\n",
        encoding="utf-8",
    )

    print("===== FUNSD EXPERIMENTAL SPLITS =====")
    print(f"Training: {len(train)}")
    print(f"Validation: {len(validation)}")
    print(f"Testing: {len(test_ids)}")
    print("Document ID overlap: None")
    print(f"Split configuration saved: {OUTPUT}")


if __name__ == "__main__":
    main()
