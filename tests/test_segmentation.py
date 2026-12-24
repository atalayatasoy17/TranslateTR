import pytest

from translatetr.preprocessing.segmentation import (
    normalize_text,
    repair_missing_whitespace,
    segment_sentences,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello.World", "Hello. World"),
        ("Bitti.Sonuç", "Bitti. Sonuç"),
        ("Stability.AI", "Stability.AI"),
        ("Doç.Dr.", "Doç.Dr."),
        ("Accuracy: 95.6%", "Accuracy: 95.6%"),
    ],
)
def test_whitespace_repair(text, expected):
    assert repair_missing_whitespace(text) == expected


def test_normalize_text():
    assert normalize_text("  A&nbsp;  B  ") == "A B"


def test_english_segmentation():
    assert segment_sentences(
        "The model was trained.It worked.",
        "en",
    ) == [
        "The model was trained.",
        "It worked.",
    ]


def test_turkish_segmentation():
    assert segment_sentences(
        "Model eğitildi.Sonuçlar yayımlandı.",
        "tr",
    ) == [
        "Model eğitildi.",
        "Sonuçlar yayımlandı.",
    ]


def test_turkish_abbreviations():
    text = "Prof. Dr. Ahmet çalışmayı tamamladı."

    assert segment_sentences(text, "tr") == [text]


def test_turkish_vs_abbreviation():
    text = "Teslimat vs. işlemleri önemlidir."

    assert segment_sentences(text, "tr") == [text]


def test_empty_text():
    assert segment_sentences("", "en") == []
    assert segment_sentences("   ", "tr") == []


def test_unsupported_language():
    with pytest.raises(ValueError):
        segment_sentences("Example", "fr")
