
import numpy as np
import pytest

from trustdoc.features.entity_features import (
    FEATURE_NAMES,
    extract_entity_features,
)


@pytest.fixture
def entity():
    return {
        "text": "Name: 123",
        "box": [10, 20, 50, 60],
        "words": [{"text": "Name:"}, {"text": "123"}],
    }


def test_feature_dimensions(entity):
    features = extract_entity_features(entity, 100, 100)
    assert features.shape == (20,)


def test_feature_names():
    assert len(FEATURE_NAMES) == 20
    assert len(set(FEATURE_NAMES)) == 20


def test_normalized_coordinates(entity):
    features = extract_entity_features(entity, 100, 100)
    assert np.isclose(features[0], 0.1)
    assert np.isclose(features[1], 0.2)


def test_normalized_dimensions(entity):
    features = extract_entity_features(entity, 100, 100)
    assert np.isclose(features[2], 0.4)
    assert np.isclose(features[3], 0.4)


def test_normalized_area(entity):
    features = extract_entity_features(entity, 100, 100)
    assert np.isclose(features[6], 0.16)


def test_empty_text(entity):
    entity["text"] = ""
    features = extract_entity_features(entity, 100, 100)

    assert features[18] == 1
    assert features[8] == 0
    assert np.isfinite(features).all()


def test_digit_detection(entity):
    features = extract_entity_features(entity, 100, 100)
    assert features[17] == 1


def test_colon_detection(entity):
    features = extract_entity_features(entity, 100, 100)
    assert features[15] == 1


def test_invalid_dimensions(entity):
    with pytest.raises(ValueError):
        extract_entity_features(entity, 0, 100)


def test_finite_features(entity):
    features = extract_entity_features(entity, 100, 100)
    assert np.isfinite(features).all()
