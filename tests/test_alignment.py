import numpy as np
import pytest

from translatetr.alignment.aligner import (
    AlignmentConfig,
    align_sentences,
    alignment_score,
    generate_sentence_spans,
)

CONFIG = AlignmentConfig()

X = np.array([1.0, 0.0])
Y = np.array([0.0, 1.0])
Z = np.array([-1.0, 0.0])


def test_generate_spans():
    spans = generate_sentence_spans(["A", "B", "C"])

    assert spans == {
        (0, 1): "A",
        (0, 2): "A B",
        (1, 1): "B",
        (1, 2): "B C",
        (2, 1): "C",
    }


def test_invalid_span_size():
    with pytest.raises(ValueError):
        generate_sentence_spans(["A"], max_size=0)


@pytest.mark.parametrize(
    ("similarity", "source_size", "target_size", "expected"),
    [
        (0.90, 1, 1, 0.30),
        (0.90, 1, 2, 0.25),
        (0.90, 2, 1, 0.25),
        (None, 1, 0, -0.15),
        (None, 0, 1, -0.15),
    ],
)
def test_alignment_score(
    similarity,
    source_size,
    target_size,
    expected,
):
    score = alignment_score(
        similarity,
        source_size,
        target_size,
        CONFIG,
    )

    assert score == pytest.approx(expected)


def test_invalid_similarity():
    with pytest.raises(ValueError):
        alignment_score(np.nan, 1, 1, CONFIG)


def test_invalid_operation():
    with pytest.raises(ValueError):
        alignment_score(0.9, 2, 2, CONFIG)


def test_one_to_one():
    result = align_sentences(
        {(0, 1): X},
        {(0, 1): X},
        1,
        1,
    )

    assert len(result) == 1
    assert result[0].operation == "1:1"
    assert result[0].similarity == pytest.approx(1.0)


def test_one_to_two():
    result = align_sentences(
        {(0, 1): X},
        {
            (0, 1): Y,
            (1, 1): Z,
            (0, 2): X,
        },
        1,
        2,
    )

    assert len(result) == 1
    assert result[0].operation == "1:2"
    assert result[0].target_indices == (0, 1)


def test_two_to_one():
    result = align_sentences(
        {
            (0, 1): Y,
            (1, 1): Z,
            (0, 2): X,
        },
        {(0, 1): X},
        2,
        1,
    )

    assert len(result) == 1
    assert result[0].operation == "2:1"
    assert result[0].source_indices == (0, 1)


def test_skip_source():
    result = align_sentences(
        {
            (0, 1): X,
            (1, 1): Z,
            (0, 2): Y,
        },
        {(0, 1): X},
        2,
        1,
    )

    assert [step.operation for step in result] == [
        "1:1",
        "1:0",
    ]


def test_skip_target():
    result = align_sentences(
        {(0, 1): X},
        {
            (0, 1): X,
            (1, 1): Z,
            (0, 2): Y,
        },
        1,
        2,
    )

    assert [step.operation for step in result] == [
        "1:1",
        "0:1",
    ]


def test_empty_documents():
    assert align_sentences({}, {}, 0, 0) == []
