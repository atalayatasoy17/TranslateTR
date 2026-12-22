import pytest
import yaml
from pydantic import ValidationError

from translatetr.preprocessing.terminology import (
    TerminologyGlossary,
    TerminologyMatcher,
    UniqueKeyLoader,
    load_glossary,
)


@pytest.fixture
def glossary():
    return load_glossary()


@pytest.fixture
def matcher(glossary):
    return TerminologyMatcher(glossary)


@pytest.fixture
def glossary_data(glossary):
    return glossary.model_dump()


def test_load_glossary(glossary):
    assert isinstance(glossary, TerminologyGlossary)

    assert glossary.languages.source == "en"
    assert glossary.languages.target == "tr"

    assert glossary.total_terms >= 50


def test_glossary_domains(glossary):
    assert "machine_learning" in glossary.domains
    assert "data_science" in glossary.domains
    assert "software_engineering" in glossary.domains


def test_glossary_settings(glossary):
    assert glossary.settings.match_whole_terms
    assert glossary.settings.prefer_longest_match
    assert not glossary.settings.case_sensitive_matching


def test_missing_glossary(tmp_path):
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_glossary(missing_path)


def test_compiled_patterns(glossary, matcher):
    assert len(matcher.patterns) == glossary.total_terms


def test_duplicate_term(glossary_data):
    glossary_data["domains"]["machine_learning"]["preserve"].append("Deep Learning")

    with pytest.raises(
        ValidationError,
        match="Duplicate or conflicting term",
    ):
        TerminologyGlossary.model_validate(glossary_data)


def test_policy_conflict(glossary_data):
    glossary_data["domains"]["machine_learning"]["translate"]["overfitting"] = (
        "aşırı öğrenme"
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate or conflicting term",
    ):
        TerminologyGlossary.model_validate(glossary_data)


def test_cross_domain_conflict(glossary_data):
    glossary_data["domains"]["data_science"]["preserve"].append("deep learning")

    with pytest.raises(
        ValidationError,
        match="Duplicate or conflicting term",
    ):
        TerminologyGlossary.model_validate(glossary_data)


def test_duplicate_contextual_translation(glossary_data):
    glossary_data["domains"]["data_science"]["contextual"]["feature"].append("özellik")

    with pytest.raises(
        ValidationError,
        match="Duplicate contextual translations",
    ):
        TerminologyGlossary.model_validate(glossary_data)


def test_empty_term(glossary_data):
    glossary_data["domains"]["machine_learning"]["preserve"].append("   ")

    with pytest.raises(ValidationError):
        TerminologyGlossary.model_validate(glossary_data)


def test_duplicate_yaml_key():
    content = """
translate:
  dataset: veri kümesi
  dataset: veri seti
"""

    with pytest.raises(ValueError, match="Duplicate YAML key"):
        yaml.load(content, Loader=UniqueKeyLoader)


def test_non_string_yaml_key():
    content = """
123: invalid
"""

    with pytest.raises(ValueError, match="keys must be strings"):
        yaml.load(content, Loader=UniqueKeyLoader)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Deep learning models suffer from overfitting.",
            ["deep learning", "overfitting"],
        ),
        (
            "Feature engineering improves accuracy.",
            ["feature engineering"],
        ),
        (
            "The API returns an authentication token.",
            ["API", "token"],
        ),
        (
            "We adjusted the learning rate and batch size.",
            ["learning rate", "batch size"],
        ),
        (
            "Gradient descent minimizes the loss function.",
            ["gradient descent", "loss function"],
        ),
        (
            "The neural network uses dropout.",
            ["dropout"],
        ),
        (
            "Machine learning requires training data.",
            ["machine learning"],
        ),
        (
            "Overfitting causes overfitting problems.",
            ["overfitting"],
        ),
        (
            "Rapid development requires careful planning.",
            [],
        ),
        (
            "It started raining yesterday.",
            [],
        ),
        (
            "",
            [],
        ),
    ],
)
def test_extract_protected_terms(matcher, text, expected):
    assert matcher.extract_protected_terms(text) == expected


def test_case_insensitive_matching(matcher):
    text = "DEEP LEARNING and Machine Learning"

    assert matcher.extract_protected_terms(text) == [
        "deep learning",
        "machine learning",
    ]


def test_longest_match_priority(matcher):
    matches = matcher.find_matches("Feature engineering")

    assert len(matches) == 1
    assert matches[0].term == "feature engineering"


def test_character_offsets(matcher):
    text = "We use deep learning and dropout."

    matches = matcher.find_matches(text)

    assert len(matches) == 2

    for match in matches:
        assert text[match.start : match.end] == match.matched_text


def test_translate_policy(matcher):
    matches = matcher.find_matches("accuracy")

    assert len(matches) == 1
    assert matches[0].policy == "translate"
    assert matches[0].domain == "data_science"


def test_contextual_policy(matcher):
    matches = matcher.find_matches("feature")

    assert len(matches) == 1
    assert matches[0].policy == "contextual"


def test_preserve_policy(matcher):
    matches = matcher.find_matches("overfitting")

    assert len(matches) == 1
    assert matches[0].policy == "preserve"


def test_punctuation_matching(matcher):
    text = "We use (deep learning), API, and dropout."

    assert matcher.extract_protected_terms(text) == [
        "deep learning",
        "API",
        "dropout",
    ]


def test_repeated_matches(matcher):
    matches = matcher.find_matches("Overfitting and overfitting")

    assert len(matches) == 2


def test_partial_word_rejection(matcher):
    assert matcher.find_matches("rapid") == []


def test_case_sensitive_matching(glossary_data):
    glossary_data["settings"]["case_sensitive_matching"] = True

    glossary = TerminologyGlossary.model_validate(glossary_data)
    matcher = TerminologyMatcher(glossary)

    assert matcher.find_matches("DEEP LEARNING") == []

    assert matcher.extract_protected_terms("deep learning") == ["deep learning"]


def test_disable_whole_term_matching(glossary_data):
    glossary_data["settings"]["match_whole_terms"] = False

    glossary = TerminologyGlossary.model_validate(glossary_data)
    matcher = TerminologyMatcher(glossary)

    assert "API" in matcher.extract_protected_terms("rapid")


def test_disable_longest_match(glossary_data):
    glossary_data["settings"]["prefer_longest_match"] = False

    glossary = TerminologyGlossary.model_validate(glossary_data)
    matcher = TerminologyMatcher(glossary)

    matches = matcher.find_matches("Feature engineering")

    assert len(matches) == 1
    assert matches[0].matched_text in {
        "Feature",
        "Feature engineering",
    }
