import numpy as np
import pytest
from sklearn.datasets import make_classification

from trustdoc.models.classical.baselines import (
    build_logistic_regression,
    build_random_forest,
)


@pytest.fixture
def dataset():
    return make_classification(
        n_samples=100,
        n_features=10,
        n_informative=6,
        n_classes=4,
        random_state=42,
    )


@pytest.fixture(params=["logistic", "forest"])
def model(request):
    if request.param == "logistic":
        return build_logistic_regression()

    return build_random_forest(n_estimators=10)


def test_model_training(model, dataset):
    x, y = dataset

    model.fit(x, y)

    np.testing.assert_array_equal(
        model.classes_,
        np.arange(4),
    )


def test_prediction_shape(model, dataset):
    x, y = dataset

    model.fit(x, y)

    assert model.predict(x).shape == (100,)


def test_probability_shape(model, dataset):
    x, y = dataset

    model.fit(x, y)

    assert model.predict_proba(x).shape == (100, 4)


def test_probability_distribution(model, dataset):
    x, y = dataset

    model.fit(x, y)

    probabilities = model.predict_proba(x)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_finite_probabilities(model, dataset):
    x, y = dataset

    model.fit(x, y)

    assert np.isfinite(model.predict_proba(x)).all()


def test_learning_performance(model, dataset):
    x, y = dataset

    model.fit(x, y)

    assert model.score(x, y) > 0.25
