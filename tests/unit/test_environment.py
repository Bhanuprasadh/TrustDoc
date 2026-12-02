import sys

import numpy as np
import pandas as pd
import sklearn

import trustdoc


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


def test_numpy():
    values = np.array([1, 2, 3])
    assert values.sum() == 6


def test_pandas():
    df = pd.DataFrame({"value": [1, 2, 3]})
    assert len(df) == 3


def test_sklearn():
    assert sklearn.__version__


def test_project_package():
    assert trustdoc.__name__ == "trustdoc"
