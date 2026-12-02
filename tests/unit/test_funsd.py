import json

import pytest
from PIL import Image

from trustdoc.datasets.funsd import FUNSDDataset


@pytest.fixture
def dataset_root(tmp_path):
    root = tmp_path / "dataset"

    images = root / "training_data" / "images"
    annotations = root / "training_data" / "annotations"

    images.mkdir(parents=True)
    annotations.mkdir(parents=True)

    Image.new("RGB", (100, 200), "white").save(images / "sample.png")

    annotation = {
        "form": [
            {
                "id": 0,
                "text": "Name",
                "label": "question",
                "box": [10, 10, 50, 30],
                "words": [
                    {
                        "text": "Name",
                        "box": [10, 10, 50, 30],
                    }
                ],
                "linking": [],
            }
        ]
    }

    (annotations / "sample.json").write_text(
        json.dumps(annotation),
        encoding="utf-8",
    )

    return root


def test_dataset_length(dataset_root):
    dataset = FUNSDDataset(dataset_root)
    assert len(dataset) == 1


def test_document_id(dataset_root):
    dataset = FUNSDDataset(dataset_root)
    assert dataset[0].document_id == "sample"


def test_image_dimensions(dataset_root):
    document = FUNSDDataset(dataset_root)[0]
    assert document.width == 100
    assert document.height == 200


def test_entity_loading(dataset_root):
    document = FUNSDDataset(dataset_root)[0]
    assert document.entities[0]["label"] == "question"


def test_invalid_split(dataset_root):
    with pytest.raises(ValueError):
        FUNSDDataset(dataset_root, split="invalid")


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        FUNSDDataset(tmp_path / "missing")


def test_dataset_iteration(dataset_root):
    dataset = FUNSDDataset(dataset_root)
    assert len(list(dataset)) == 1
