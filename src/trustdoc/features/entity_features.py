import string

import numpy as np

FEATURE_NAMES = (
    "x",
    "y",
    "width",
    "height",
    "center_x",
    "center_y",
    "area",
    "aspect_ratio",
    "char_count",
    "word_count",
    "digit_ratio",
    "uppercase_ratio",
    "lowercase_ratio",
    "alphabetic_ratio",
    "punctuation_ratio",
    "has_colon",
    "has_question_mark",
    "has_digits",
    "is_empty_text",
    "annotated_word_count",
)


def extract_entity_features(
    entity: dict,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid image dimensions")

    x1, y1, x2, y2 = entity["box"]

    width = x2 - x1
    height = y2 - y1

    text = entity["text"].strip()
    char_count = len(text)
    denominator = max(char_count, 1)

    digits = sum(c.isdigit() for c in text)
    uppercase = sum(c.isupper() for c in text)
    lowercase = sum(c.islower() for c in text)
    alphabetic = sum(c.isalpha() for c in text)

    punctuation = sum(c in string.punctuation for c in text)

    features = [
        x1 / image_width,
        y1 / image_height,
        width / image_width,
        height / image_height,
        (x1 + x2) / (2 * image_width),
        (y1 + y2) / (2 * image_height),
        (width * height) / (image_width * image_height),
        width / max(height, 1),
        char_count,
        len(text.split()),
        digits / denominator,
        uppercase / denominator,
        lowercase / denominator,
        alphabetic / denominator,
        punctuation / denominator,
        float(":" in text),
        float("?" in text),
        float(digits > 0),
        float(not text),
        len(entity["words"]),
    ]

    return np.asarray(features, dtype=np.float32)
