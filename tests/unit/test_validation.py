import pytest

from trustdoc.datasets.validation import is_valid_box


@pytest.mark.parametrize(
    "box, expected",
    [
        ([10, 10, 50, 50], True),
        ([0, 0, 100, 100], True),
        ([-1, 10, 50, 50], False),
        ([10, 10, 101, 50], False),
        ([50, 10, 10, 50], False),
        ([10, 50, 50, 10], False),
        ([10, 10, 10, 50], False),
        ([10, 10, 50], False),
        (None, False),
    ],
)
def test_bounding_box_validation(box, expected):
    assert is_valid_box(box, 100, 100) == expected
