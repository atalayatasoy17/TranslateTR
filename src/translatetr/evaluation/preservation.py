import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from translatetr.evaluation.schema import get_terminology_matcher
from translatetr.preprocessing.terminology import TerminologyMatcher


@dataclass(frozen=True)
class TerminologyResult:
    """Represent terminology preservation results for one translation."""

    expected_terms: tuple[str, ...]
    preserved_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]

    @property
    def expected_count(self) -> int:
        return len(self.expected_terms)

    @property
    def preserved_count(self) -> int:
        return len(self.preserved_terms)

    @property
    def missing_count(self) -> int:
        return len(self.missing_terms)

    @property
    def preservation_rate(self) -> float | None:
        """Return the percentage of preserved terminology."""

        if self.expected_count == 0:
            return None

        return self.preserved_count / self.expected_count * 100


def evaluate_terminology(
    prediction: str,
    protected_terms: Sequence[str],
    matcher: TerminologyMatcher | None = None,
) -> TerminologyResult:
    """Evaluate preservation of canonical glossary terms."""

    if not isinstance(prediction, str):
        raise TypeError("Prediction must be a string.")

    if isinstance(protected_terms, (str, bytes)):
        raise TypeError("Protected terms must be a sequence of strings.")

    if matcher is None:
        matcher = get_terminology_matcher()

    case_sensitive = matcher.glossary.settings.case_sensitive_matching

    def normalize(term: str) -> str:
        return term if case_sensitive else term.casefold()

    expected = []
    seen = set()

    for term in protected_terms:
        if not isinstance(term, str):
            raise TypeError("Each protected term must be a string.")

        term = term.strip()

        if not term:
            raise ValueError("Protected terms cannot be empty.")

        normalized = normalize(term)

        if normalized not in seen:
            expected.append(term)
            seen.add(normalized)

    detected = {normalize(term) for term in matcher.extract_protected_terms(prediction)}

    preserved = []
    missing = []

    for term in expected:
        if normalize(term) in detected:
            preserved.append(term)
        else:
            missing.append(term)

    return TerminologyResult(
        expected_terms=tuple(expected),
        preserved_terms=tuple(preserved),
        missing_terms=tuple(missing),
    )


type Language = Literal["en", "tr"]


@dataclass(frozen=True)
class NumericalValue:
    """Represent a normalized numerical expression."""

    value: Decimal
    is_percentage: bool = False


NUMBER_PATTERN = re.compile(
    r"""
    (?<!\w)
    (?P<prefix_percent>(?:%|yüzde\b)[ \t]*)?
    (?P<sign>[+\-−])?
    (?P<number>\d+(?:[.,]\d+)*)
    (?P<suffix_percent>
        [ \t]*
        (?:
            %
            | percent\b(?![ \t]+points?\b)
        )
    )?
    (?!\w)
    """,
    re.VERBOSE | re.IGNORECASE,
)


def normalize_number(
    text: str,
    language: Language,
) -> Decimal:
    """Normalize localized and mixed-format numerical expressions."""

    if language not in ("en", "tr"):
        raise ValueError("Language must be 'en' or 'tr'.")

    text = text.strip().replace("−", "-")

    if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)*", text):
        raise ValueError(f"Invalid numerical expression: {text!r}")

    unsigned = text.lstrip("+-")
    sign = "-" if text.startswith("-") else ""

    if "." in unsigned and "," in unsigned:
        decimal_separator = "." if unsigned.rfind(".") > unsigned.rfind(",") else ","

        thousands_separator = "," if decimal_separator == "." else "."

        pattern = (
            rf"\d{{1,3}}"
            rf"(?:{re.escape(thousands_separator)}\d{{3}})+"
            rf"{re.escape(decimal_separator)}\d+"
        )

        if not re.fullmatch(pattern, unsigned):
            raise ValueError(f"Invalid numerical format: {text!r}")

        normalized = unsigned.replace(thousands_separator, "")
        normalized = normalized.replace(decimal_separator, ".")

    elif "." in unsigned or "," in unsigned:
        separator = "." if "." in unsigned else ","
        parts = unsigned.split(separator)

        if len(parts) > 2:
            if not (
                1 <= len(parts[0]) <= 3 and all(len(part) == 3 for part in parts[1:])
            ):
                raise ValueError(f"Invalid numerical format: {text!r}")

            normalized = "".join(parts)

        else:
            integer, fraction = parts

            thousands_separator = "," if language == "en" else "."

            is_thousands = (
                separator == thousands_separator
                and len(fraction) == 3
                and 1 <= len(integer) <= 3
                and int(integer) != 0
            )

            if is_thousands:
                normalized = integer + fraction
            else:
                normalized = f"{integer}.{fraction}"

    else:
        normalized = unsigned

    return Decimal(sign + normalized)


def extract_numbers(
    text: str,
    language: Language,
) -> list[NumericalValue]:
    """Extract normalized numerical expressions from text."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if language not in ("en", "tr"):
        raise ValueError("Language must be 'en' or 'tr'.")

    numbers = []

    for match in NUMBER_PATTERN.finditer(text):
        sign = match.group("sign") or ""
        number = match.group("number")

        is_percentage = bool(
            match.group("prefix_percent") or match.group("suffix_percent")
        )

        following_text = text[match.end() :]

        if re.match(
            r"\s+(?:puan|percentage\s+points?)\b",
            following_text,
            flags=re.IGNORECASE,
        ):
            is_percentage = False

        value = normalize_number(
            sign + number,
            language,
        )

        numbers.append(
            NumericalValue(
                value=value,
                is_percentage=is_percentage,
            )
        )

    return numbers


@dataclass(frozen=True)
class NumericalResult:
    """Represent numerical preservation results for one translation."""

    expected_numbers: tuple[NumericalValue, ...]
    predicted_numbers: tuple[NumericalValue, ...]
    preserved_numbers: tuple[NumericalValue, ...]
    missing_numbers: tuple[NumericalValue, ...]
    extra_numbers: tuple[NumericalValue, ...]

    @property
    def expected_count(self) -> int:
        return len(self.expected_numbers)

    @property
    def predicted_count(self) -> int:
        return len(self.predicted_numbers)

    @property
    def preserved_count(self) -> int:
        return len(self.preserved_numbers)

    @property
    def missing_count(self) -> int:
        return len(self.missing_numbers)

    @property
    def extra_count(self) -> int:
        return len(self.extra_numbers)

    @property
    def preservation_rate(self) -> float | None:
        """Return the percentage of preserved numerical values."""

        if self.expected_count == 0:
            return None

        return self.preserved_count / self.expected_count * 100

    @property
    def exact_match(self) -> bool | None:
        """Check whether all numerical values match exactly."""

        if self.expected_count == 0 and self.predicted_count == 0:
            return None

        return self.missing_count == 0 and self.extra_count == 0


def evaluate_numerical_preservation(
    source: str,
    prediction: str,
    source_language: Language = "en",
    target_language: Language = "tr",
) -> NumericalResult:
    """Evaluate numerical preservation including repeated values."""

    expected = extract_numbers(
        source,
        source_language,
    )

    predicted = extract_numbers(
        prediction,
        target_language,
    )

    expected_counter = Counter(expected)
    predicted_counter = Counter(predicted)

    preserved = expected_counter & predicted_counter
    missing = expected_counter - predicted_counter
    extra = predicted_counter - expected_counter

    return NumericalResult(
        expected_numbers=tuple(expected),
        predicted_numbers=tuple(predicted),
        preserved_numbers=tuple(preserved.elements()),
        missing_numbers=tuple(missing.elements()),
        extra_numbers=tuple(extra.elements()),
    )


# Backtick-delimited inline snippets and fenced blocks. Keep whitespace intact.
_CODE = re.compile(
    r"(?<!`)(?:(?P<fence>`{3,})(?!`)[\s\S]*?(?<!`)(?P=fence)|"
    r"(?P<inline>`{1,2})(?!`)[^\n]+?(?<!`)(?P=inline))(?!`)"
)
_SYMBOL = re.compile(r"<=|>=|!=|==|->|=>|[<>=≤≥≠±×÷−≈≃∑∏∫√∞∂→←⇒Α-ΡΣ-Ωα-ω]")


def extract_code(text: str) -> list[str]:
    """Return backtick-delimited snippets with their delimiters."""
    return [m.group() for m in _CODE.finditer(text)]


def extract_mathematical_symbols(text: str) -> list[str]:
    """Extract literal operators and Greek letters outside marked code."""
    return _SYMBOL.findall(_CODE.sub(" ", text))


@dataclass(frozen=True)
class PreservationResult:
    """Compare items by spelling and multiplicity, ignoring sentence order."""

    expected: tuple[str, ...]
    predicted: tuple[str, ...]

    @property
    def preserved(self) -> tuple[str, ...]:
        return tuple((Counter(self.expected) & Counter(self.predicted)).elements())

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple((Counter(self.expected) - Counter(self.predicted)).elements())

    @property
    def extra(self) -> tuple[str, ...]:
        return tuple((Counter(self.predicted) - Counter(self.expected)).elements())

    @property
    def expected_count(self) -> int:
        return len(self.expected)

    @property
    def predicted_count(self) -> int:
        return len(self.predicted)

    @property
    def preserved_count(self) -> int:
        return len(self.preserved)

    @property
    def missing_count(self) -> int:
        return len(self.missing)

    @property
    def extra_count(self) -> int:
        return len(self.extra)

    @property
    def preservation_rate(self) -> float | None:
        if not self.expected:
            return None
        return 100 * self.preserved_count / self.expected_count

    @property
    def exact_match(self) -> bool | None:
        if not self.expected and not self.predicted:
            return None
        return not self.missing and not self.extra


def evaluate_mathematical_symbol_preservation(
    source: str, prediction: str
) -> PreservationResult:
    """Check symbol counts without inferring the meaning of equations."""
    return PreservationResult(
        tuple(extract_mathematical_symbols(source)),
        tuple(extract_mathematical_symbols(prediction)),
    )


def evaluate_code_preservation(source: str, prediction: str) -> PreservationResult:
    """Require exact code content and backtick formatting."""
    return PreservationResult(
        tuple(extract_code(source)), tuple(extract_code(prediction))
    )
