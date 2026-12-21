import pytest

from translatetr.evaluation.dataset import (
    load_evaluation_dataset,
    validate_dataset,
)


def test_load_evaluation_dataset():
    samples = load_evaluation_dataset()

    assert isinstance(samples, list)
    assert len(samples) > 0
    assert {"id", "category", "source"} <= samples[0].keys()


def test_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_evaluation_dataset(tmp_path / "missing.json")


def test_valid_dataset():
    samples = [
        {
            "id": 1,
            "category": "General",
            "source": "Hello world.",
        }
    ]

    validate_dataset(samples)


def test_duplicate_ids():
    samples = [
        {"id": 1, "category": "General", "source": "Hello."},
        {"id": 1, "category": "Technical", "source": "Data."},
    ]

    with pytest.raises(ValueError, match="Duplicate ID"):
        validate_dataset(samples)


@pytest.mark.parametrize(
    "samples",
    [
        [],
        {},
        ["invalid"],
        [{"id": 1}],
        [{"id": -1, "category": "Test", "source": "Hello"}],
        [{"id": "abc", "category": "Test", "source": "Hello"}],
        [{"id": 1, "category": "", "source": "Hello"}],
        [{"id": 1, "category": "Test", "source": ""}],
        [{"id": 1, "category": "Test", "source": None}],
    ],
)
def test_invalid_dataset(samples):
    with pytest.raises(ValueError):
        validate_dataset(samples)
