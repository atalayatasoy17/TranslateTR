from dataclasses import FrozenInstanceError
from decimal import Decimal

import pytest

from translatetr.evaluation.preservation import (
    NumericalResult,
    NumericalValue,
    TerminologyResult,
    evaluate_code_preservation,
    evaluate_mathematical_symbol_preservation,
    evaluate_numerical_preservation,
    evaluate_terminology,
    extract_code,
    extract_mathematical_symbols,
    extract_numbers,
    normalize_number,
)
from translatetr.preprocessing.terminology import (
    TerminologyMatcher,
    load_glossary,
)


class TestTerminologyResult:
    def test_counts(self):
        result = TerminologyResult(
            expected_terms=("dropout", "overfitting"),
            preserved_terms=("dropout",),
            missing_terms=("overfitting",),
        )

        assert result.expected_count == 2
        assert result.preserved_count == 1
        assert result.missing_count == 1
        assert result.preservation_rate == 50.0

    def test_immutable_result(self):
        result = TerminologyResult(
            expected_terms=("dropout",),
            preserved_terms=("dropout",),
            missing_terms=(),
        )

        with pytest.raises(FrozenInstanceError):
            result.expected_terms = ()


class TestEvaluateTerminology:
    @pytest.mark.parametrize(
        ("prediction", "expected_rate"),
        [
            ("Dropout ve overfitting", 100.0),
            ("Dropout kullanıldı.", 50.0),
            ("Overfitting gözlemlendi.", 50.0),
            ("Model başarıyla eğitildi.", 0.0),
            ("", 0.0),
            ("   ", 0.0),
        ],
    )
    def test_preservation_rate(self, prediction, expected_rate):
        result = evaluate_terminology(
            prediction,
            ["dropout", "overfitting"],
        )

        assert result.preservation_rate == expected_rate

    def test_no_protected_terms(self):
        result = evaluate_terminology(
            "Bugün hava güzel.",
            [],
        )

        assert result.expected_count == 0
        assert result.preserved_count == 0
        assert result.missing_count == 0
        assert result.preservation_rate is None

    def test_case_insensitive(self):
        result = evaluate_terminology(
            "DEEP LEARNING ve Overfitting",
            ["deep learning", "overfitting"],
        )

        assert result.preservation_rate == 100.0

    def test_duplicate_expected_terms(self):
        result = evaluate_terminology(
            "Dropout kullanıldı.",
            ["dropout", "dropout", "Dropout"],
        )

        assert result.expected_count == 1
        assert result.preserved_count == 1

    def test_repeated_prediction_terms(self):
        result = evaluate_terminology(
            "Dropout, dropout ve dropout.",
            ["dropout"],
        )

        assert result.preserved_count == 1
        assert result.preservation_rate == 100.0

    def test_whitespace_normalization(self):
        result = evaluate_terminology(
            "Dropout kullanıldı.",
            ["  dropout  "],
        )

        assert result.expected_terms == ("dropout",)
        assert result.preservation_rate == 100.0

    def test_multiword_term(self):
        result = evaluate_terminology(
            "Learning rate değeri azaltıldı.",
            ["learning rate"],
        )

        assert result.preservation_rate == 100.0

    def test_partial_word_does_not_match(self):
        result = evaluate_terminology(
            "DropoutXYZ",
            ["dropout"],
        )

        assert result.preservation_rate == 0.0

    def test_apostrophe_suffix(self):
        result = evaluate_terminology(
            "API'nin yanıtı incelendi.",
            ["API"],
        )

        assert result.preservation_rate == 100.0

    def test_alias_matching(self):
        result = evaluate_terminology(
            "20 epochs sonunda eğitim tamamlandı.",
            ["epoch"],
        )

        assert result.preservation_rate == 100.0

    def test_inline_code_excluded(self):
        result = evaluate_terminology(
            "İstek `/api/users` adresine gönderildi.",
            ["API"],
        )

        assert result.preservation_rate == 0.0

    def test_preserved_and_missing_terms(self):
        result = evaluate_terminology(
            "Dropout kullanıldı.",
            ["dropout", "overfitting"],
        )

        assert result.preserved_terms == ("dropout",)
        assert result.missing_terms == ("overfitting",)

    def test_custom_matcher(self):
        matcher = TerminologyMatcher(load_glossary())

        result = evaluate_terminology(
            "Batch size artırıldı.",
            ["batch size"],
            matcher=matcher,
        )

        assert result.preservation_rate == 100.0

    @pytest.mark.parametrize("prediction", [None, 123, []])
    def test_invalid_prediction(self, prediction):
        with pytest.raises(TypeError):
            evaluate_terminology(prediction, ["dropout"])

    @pytest.mark.parametrize(
        "terms",
        ["dropout", b"dropout", [123], [None]],
    )
    def test_invalid_term_types(self, terms):
        with pytest.raises(TypeError):
            evaluate_terminology("Test", terms)

    @pytest.mark.parametrize("terms", [[""], ["   "]])
    def test_empty_terms(self, terms):
        with pytest.raises(ValueError):
            evaluate_terminology("Test", terms)


class TestNormalizeNumber:
    @pytest.mark.parametrize(
        ("text", "language", "expected"),
        [
            ("42", "en", "42"),
            ("42", "tr", "42"),
            ("0.001", "en", "0.001"),
            ("0.001", "tr", "0.001"),
            ("0,001", "tr", "0.001"),
            ("4.8", "tr", "4.8"),
            ("4,8", "tr", "4.8"),
            ("1,500", "en", "1500"),
            ("1.500", "tr", "1500"),
            ("1,234.56", "en", "1234.56"),
            ("1.234,56", "tr", "1234.56"),
            ("1,234,567", "en", "1234567"),
            ("1.234.567", "tr", "1234567"),
            ("-3.5", "en", "-3.5"),
            ("−3,5", "tr", "-3.5"),
            ("+12.5", "en", "12.5"),
            ("  42  ", "en", "42"),
            ("0", "tr", "0"),
        ],
    )
    def test_valid_numbers(self, text, language, expected):
        assert normalize_number(text, language) == Decimal(expected)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            "abc",
            "12abc",
            "--10",
            "1..2",
            "1.2.3",
            "1,23,456",
            "1,23.45",
            "12.34,56",
        ],
    )
    def test_invalid_format(self, text):
        with pytest.raises(ValueError):
            normalize_number(text, "en")

    def test_invalid_language(self):
        with pytest.raises(ValueError):
            normalize_number("10", "de")


class TestExtractNumbers:
    @pytest.mark.parametrize(
        ("text", "language", "value", "percentage"),
        [
            ("95%", "en", "95", True),
            ("%95", "tr", "95", True),
            ("% 95", "tr", "95", True),
            ("yüzde 95", "tr", "95", True),
            ("Yüzde 95", "tr", "95", True),
            ("95 percent", "en", "95", True),
            ("yüzde 92.6", "tr", "92.6", True),
            ("yüzde 89,4", "tr", "89.4", True),
            ("3.2 percentage points", "en", "3.2", False),
            ("3,2 yüzde puan", "tr", "3.2", False),
            ("yüzde 3,2 puan", "tr", "3.2", False),
            ("-5 degrees", "en", "-5", False),
            ("−5 derece", "tr", "-5", False),
            ("20 epoch", "tr", "20", False),
        ],
    )
    def test_extraction(self, text, language, value, percentage):
        result = extract_numbers(text, language)

        assert result == [
            NumericalValue(
                value=Decimal(value),
                is_percentage=percentage,
            )
        ]

    def test_multiple_numbers(self):
        result = extract_numbers(
            "After 20 epochs, loss decreased from 0.85 to 0.12.",
            "en",
        )

        assert result == [
            NumericalValue(Decimal("20")),
            NumericalValue(Decimal("0.85")),
            NumericalValue(Decimal("0.12")),
        ]

    def test_repeated_numbers(self):
        result = extract_numbers("10 and 10", "en")

        assert len(result) == 2

    def test_no_numbers(self):
        assert extract_numbers("Model eğitildi.", "tr") == []

    def test_empty_text(self):
        assert extract_numbers("", "en") == []

    def test_invalid_text(self):
        with pytest.raises(TypeError):
            extract_numbers(None, "en")

    def test_invalid_language(self):
        with pytest.raises(ValueError):
            extract_numbers("42", "fr")


class TestNumericalResult:
    def test_counts(self):
        first = NumericalValue(Decimal("10"))
        second = NumericalValue(Decimal("20"))
        third = NumericalValue(Decimal("30"))

        result = NumericalResult(
            expected_numbers=(first, second),
            predicted_numbers=(first, third),
            preserved_numbers=(first,),
            missing_numbers=(second,),
            extra_numbers=(third,),
        )

        assert result.expected_count == 2
        assert result.predicted_count == 2
        assert result.preserved_count == 1
        assert result.missing_count == 1
        assert result.extra_count == 1
        assert result.preservation_rate == 50.0
        assert result.exact_match is False

    def test_immutable_value(self):
        value = NumericalValue(Decimal("10"))

        with pytest.raises(FrozenInstanceError):
            value.value = Decimal("20")

    def test_immutable_result(self):
        result = evaluate_numerical_preservation("10", "10")

        with pytest.raises(FrozenInstanceError):
            result.expected_numbers = ()


class TestNumericalPreservation:
    @pytest.mark.parametrize(
        ("source", "prediction", "rate", "exact"),
        [
            ("95%", "%95", 100.0, True),
            ("0.001", "0,001", 100.0, True),
            ("0.001", "0.001", 100.0, True),
            ("1,500", "1.500", 100.0, True),
            ("95%", "%59", 0.0, False),
            ("10 and 20", "10", 50.0, False),
            ("10", "10 ve 20", 100.0, False),
            ("404 and 500", "500 ve 404", 100.0, True),
            ("10 and 10", "10", 50.0, False),
            ("-5", "5", 0.0, False),
            ("95%", "95", 0.0, False),
            ("95", "%95", 0.0, False),
            ("No numbers", "Sayı yok", None, None),
            ("No numbers", "10 sayı", None, False),
            ("10 samples", "", 0.0, False),
            ("", "", None, None),
        ],
    )
    def test_preservation(self, source, prediction, rate, exact):
        result = evaluate_numerical_preservation(
            source,
            prediction,
        )

        assert result.preservation_rate == rate
        assert result.exact_match is exact

    def test_missing_numbers(self):
        result = evaluate_numerical_preservation(
            "10 and 20",
            "10",
        )

        assert result.missing_numbers == (NumericalValue(Decimal("20")),)

    def test_extra_numbers(self):
        result = evaluate_numerical_preservation(
            "10",
            "10 ve 20",
        )

        assert result.extra_numbers == (NumericalValue(Decimal("20")),)

    def test_changed_number(self):
        result = evaluate_numerical_preservation(
            "Accuracy reached 95%.",
            "Doğruluk %85 oldu.",
        )

        assert result.missing_count == 1
        assert result.extra_count == 1
        assert result.preserved_count == 0

    def test_reversed_languages(self):
        result = evaluate_numerical_preservation(
            "Doğruluk %95,5 oldu.",
            "Accuracy reached 95.5%.",
            source_language="tr",
            target_language="en",
        )

        assert result.exact_match is True


@pytest.mark.parametrize(
    "symbol",
    list("<>=≤≥≠±×÷−≈≃∑∏∫√∞∂→←⇒αβγλθμσ") + ["<=", ">=", "!=", "==", "->", "=>"],
)
def test_math_symbols(symbol):
    assert extract_mathematical_symbols(f"x {symbol} 5") == [symbol]


def test_math_ignores_code():
    assert extract_mathematical_symbols("α = 1 `x < 2` and ```py\nx ≥ 0\n```") == [
        "α",
        "=",
    ]


def test_math_baseline():
    result = evaluate_mathematical_symbol_preservation(
        "α = 0.001, ≥ 95%", "= 0.001, %95"
    )
    assert result.preserved == ("=",)
    assert result.missing == ("α", "≥")
    assert result.preservation_rate == pytest.approx(100 / 3)


@pytest.mark.parametrize(
    "snippet",
    [
        "`None`",
        "`/api/users`",
        "`pip install -r requirements.txt`",
        "``a ` b``",
        "```py\nx = 1\n```",
    ],
)
def test_code_extraction(snippet):
    assert extract_code(f"Use {snippet} now.") == [snippet]


def test_no_cross_line_inline_code():
    assert extract_code("Missing `end\nUse `None`.") == ["`None`"]


@pytest.mark.parametrize("prediction", ["None", "`none`", "` None`", "`None", ""])
def test_strict_code(prediction):
    result = evaluate_code_preservation("`None`", prediction)
    assert result.preservation_rate == 0
    assert result.exact_match is False


@pytest.mark.parametrize(
    ("evaluate", "a", "b"),
    [
        (evaluate_code_preservation, "`a`", "`b`"),
        (evaluate_mathematical_symbol_preservation, "≥", "<"),
    ],
)
def test_preservation_counts(evaluate, a, b):
    empty = evaluate("text", "metin")
    assert empty.exact_match is None
    assert empty.preservation_rate is None
    assert evaluate("", a).exact_match is False
    result = evaluate(f"{a} {a}", f"{a} {b}")
    assert result.expected_count == result.predicted_count == 2
    assert result.preserved_count == result.missing_count == result.extra_count == 1
    assert result.extra == (b,)
    assert result.missing == (a,)
    assert result.preservation_rate == 50
    assert result.exact_match is False
    assert evaluate(f"{a} {b}", f"{b} {a}").exact_match is True
