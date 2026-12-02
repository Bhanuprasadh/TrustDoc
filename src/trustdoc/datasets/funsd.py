import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from PIL import Image

LABELS = ("header", "question", "answer", "other")


@dataclass(frozen=True)
class FUNSDDocument:
    document_id: str
    split: str
    image_path: Path
    annotation_path: Path
    width: int
    height: int
    entities: list[dict]


class FUNSDDataset:
    SPLITS: ClassVar[dict[str, str]] = {
        "train": "training_data",
        "test": "testing_data",
    }

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
    ):
        if split not in self.SPLITS:
            raise ValueError(f"Invalid split: {split}")

        self.root = Path(root)
        self.split = split
        self.split_dir = self.root / self.SPLITS[split]

        self.image_dir = self.split_dir / "images"
        self.annotation_dir = self.split_dir / "annotations"

        if not self.image_dir.is_dir():
            raise FileNotFoundError(self.image_dir)

        if not self.annotation_dir.is_dir():
            raise FileNotFoundError(self.annotation_dir)

        self.annotation_files = sorted(self.annotation_dir.glob("*.json"))

        if not self.annotation_files:
            raise ValueError("No annotations found")

    def __len__(self):
        return len(self.annotation_files)

    def __getitem__(self, index: int) -> FUNSDDocument:
        annotation_path = self.annotation_files[index]
        document_id = annotation_path.stem

        image_path = self.image_dir / f"{document_id}.png"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with annotation_path.open(encoding="utf-8") as file:
            annotation = json.load(file)

        with Image.open(image_path) as image:
            width, height = image.size

        return FUNSDDocument(
            document_id=document_id,
            split=self.split,
            image_path=image_path,
            annotation_path=annotation_path,
            width=width,
            height=height,
            entities=annotation["form"],
        )

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]
