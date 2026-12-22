import pytest
from pydantic import ValidationError

from translatetr.evaluation.schema import EvaluationSample


@pytest.fixture
def valid_sample() -> dict:
    """Return a valid custom evaluation sample."""

    return {
        "id": "TR-0001",
        "source": "Machine learning requires high-quality data.",
        "reference": "Machine learning yüksek kaliteli veri gerektirir.",
        "category": "machine_learning",
        "difficulty": "easy",
        "protected_terms": ["Machine learning"],
        "tags": ["technical_terminology"],
        "origin": "custom",
    }


def test_valid_custom_sample(valid_sample):
    sample = EvaluationSample(**valid_sample)

    assert sample.id == "TR-0001"
    assert sample.category == "machine_learning"
    assert sample.origin == "custom"
    assert sample.source_dataset is None
    assert sample.source_id is None
    assert sample.source_version is None


def test_valid_public_sample(valid_sample):
    valid_sample.update(
        {
            "origin": "public",
            "source_dataset": "example_dataset",
            "source_id": "123",
            "source_version": "1.0",
        }
    )

    sample = EvaluationSample(**valid_sample)

    assert sample.origin == "public"
    assert sample.source_dataset == "example_dataset"


def test_default_lists(valid_sample):
    del valid_sample["protected_terms"]
    del valid_sample["tags"]

    sample = EvaluationSample(**valid_sample)

    assert sample.protected_terms == []
    assert sample.tags == []


def test_whitespace_removal(valid_sample):
    valid_sample["source"] = "   Machine learning requires data.   "

    sample = EvaluationSample(**valid_sample)

    assert sample.source == "Machine learning requires data."


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "INVALID-ID"),
        ("id", "TR-1"),
        ("id", "tr-0001"),
        ("source", ""),
        ("source", "   "),
        ("reference", ""),
        ("reference", "   "),
        ("category", "invalid_category"),
        ("difficulty", "extreme"),
        ("origin", "unknown"),
        ("tags", ["invalid_tag"]),
    ],
)
def test_invalid_fields(valid_sample, field, value):
    valid_sample[field] = value

    with pytest.raises(ValidationError) as exc_info:
        EvaluationSample(**valid_sample)

    assert exc_info.value.errors()[0]["loc"][0] == field


def test_duplicate_protected_terms(valid_sample):
    valid_sample["protected_terms"] = [
        "Machine learning",
        "machine learning",
    ]

    with pytest.raises(ValidationError, match="Protected terms must be unique"):
        EvaluationSample(**valid_sample)


def test_empty_protected_term(valid_sample):
    valid_sample["protected_terms"] = [" "]

    with pytest.raises(ValidationError, match="Protected terms cannot be empty"):
        EvaluationSample(**valid_sample)


def test_duplicate_tags(valid_sample):
    valid_sample["tags"] = ["negation", "negation"]

    with pytest.raises(ValidationError, match="Tags must be unique"):
        EvaluationSample(**valid_sample)


def test_missing_protected_term(valid_sample):
    valid_sample["protected_terms"] = ["overfitting"]

    with pytest.raises(ValidationError, match="was not found"):
        EvaluationSample(**valid_sample)


def test_case_insensitive_term_matching(valid_sample):
    valid_sample["protected_terms"] = ["machine learning"]

    sample = EvaluationSample(**valid_sample)

    assert sample.protected_terms == ["machine learning"]


def test_partial_word_matching(valid_sample):
    valid_sample["source"] = "Training requires data."
    valid_sample["protected_terms"] = ["AI"]

    with pytest.raises(ValidationError, match="was not found"):
        EvaluationSample(**valid_sample)


def test_special_character_term(valid_sample):
    valid_sample["source"] = "C++ is a programming language."
    valid_sample["reference"] = "C++ bir programlama dilidir."
    valid_sample["protected_terms"] = ["C++"]

    sample = EvaluationSample(**valid_sample)

    assert sample.protected_terms == ["C++"]


@pytest.mark.parametrize(
    "missing_field",
    ["source_dataset", "source_id", "source_version"],
)
def test_missing_public_metadata(valid_sample, missing_field):
    valid_sample.update(
        {
            "origin": "public",
            "source_dataset": "example_dataset",
            "source_id": "123",
            "source_version": "1.0",
        }
    )

    del valid_sample[missing_field]

    with pytest.raises(ValidationError, match="Public samples require"):
        EvaluationSample(**valid_sample)


@pytest.mark.parametrize(
    "field",
    ["source_dataset", "source_id", "source_version"],
)
def test_invalid_custom_metadata(valid_sample, field):
    valid_sample[field] = "unexpected"

    with pytest.raises(ValidationError, match="Custom samples must not"):
        EvaluationSample(**valid_sample)


def test_extra_field(valid_sample):
    valid_sample["unexpected_field"] = "unexpected"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EvaluationSample(**valid_sample)


def test_json_round_trip(valid_sample):
    sample = EvaluationSample(**valid_sample)

    serialized = sample.model_dump_json()

    restored = EvaluationSample.model_validate_json(serialized)

    assert restored == sample


def test_protected_term_alias(valid_sample):
    valid_sample["source"] = "The model was trained for 20 epochs."

    valid_sample["reference"] = "Model 20 epoch boyunca eğitildi."

    valid_sample["protected_terms"] = ["epoch"]

    sample = EvaluationSample(**valid_sample)

    assert sample.protected_terms == ["epoch"]


def test_multiple_protected_aliases(valid_sample):
    valid_sample["source"] = "The APIs return authentication tokens."

    valid_sample["reference"] = "API'ler kimlik doğrulama token'larını döndürür."

    valid_sample["protected_terms"] = ["API", "token"]

    sample = EvaluationSample(**valid_sample)

    assert sample.protected_terms == ["API", "token"]


def test_missing_alias_rejection(valid_sample):
    valid_sample["source"] = "The model was trained."

    valid_sample["protected_terms"] = ["epoch"]

    with pytest.raises(
        ValidationError,
        match="was not found",
    ):
        EvaluationSample(**valid_sample)


def test_mathematical_symbols_tag(valid_sample):
    valid_sample["source"] = "Accuracy was ≥ 95%."
    valid_sample["reference"] = "Doğruluk ≥ %95 idi."
    valid_sample["protected_terms"] = []
    valid_sample["tags"] = [
        "mathematical_symbols",
        "numerical_accuracy",
    ]

    sample = EvaluationSample(**valid_sample)

    assert "mathematical_symbols" in sample.tags
