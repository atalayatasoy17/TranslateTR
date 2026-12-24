"""English and Turkish sentence segmentation utilities."""

import html
import re
import unicodedata

import pysbd

_EN_SEGMENTER = pysbd.Segmenter(
    language="en",
    clean=False,
)

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")

_MISSING_SPACE = re.compile(r"(?<=[a-zçğıöşü])\.(?=[A-ZÇĞİÖŞÜ])")

_TURKISH_ABBREVIATIONS = re.compile(
    r"\b(?:Prof|Dr|Doç|Yrd|Arş|Gör|Öğr|T\.C|"
    r"No|Şek|örn|bkz|vd|vb|vs|Sn|Uzm|Yük|Müh|"
    r"İng|Alm|Fr|Ltd|Şti|subsp)\.$",
    flags=re.IGNORECASE,
)

_ORDINAL_PATTERN = re.compile(r"(?<!\w)\d{1,3}\.$")

_INITIAL_PATTERN = re.compile(r"(?<!\w)[A-ZÇĞİÖŞÜ]\.$")

_PROTECTED_EXPRESSIONS = (
    "Stability.AI",
    "Doç.Dr.",
    "Prof.Dr.",
    "Node.Js",
)


def normalize_text(text: str) -> str:
    """Normalize whitespace, Unicode and HTML entities."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)

    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    return re.sub(r"\s+", " ", text).strip()


def repair_missing_whitespace(text: str) -> str:
    """Repair missing whitespace after sentence boundaries."""

    protected_positions = set()

    for expression in _PROTECTED_EXPRESSIONS:
        for match in re.finditer(
            re.escape(expression),
            text,
            flags=re.IGNORECASE,
        ):
            protected_positions.update(range(match.start(), match.end() - 1))

    def replace_match(match: re.Match[str]) -> str:
        if match.start() in protected_positions:
            return "."

        return ". "

    return _MISSING_SPACE.sub(replace_match, text)


def _split_turkish(text: str) -> list[str]:
    """Split Turkish sentences using contextual rules."""

    parts = _SENTENCE_BOUNDARY.split(text)
    sentences: list[str] = []

    for part in parts:
        part = part.strip()

        if not part:
            continue

        if not sentences:
            sentences.append(part)
            continue

        previous = sentences[-1]

        is_abbreviation = _TURKISH_ABBREVIATIONS.search(previous)

        is_ordinal = _ORDINAL_PATTERN.search(previous) and part[0].islower()

        is_initial = _INITIAL_PATTERN.search(previous) and part[0].isupper()

        if is_abbreviation or is_ordinal or is_initial:
            sentences[-1] += " " + part
        else:
            sentences.append(part)

    return sentences


def segment_sentences(
    text: str,
    language: str,
) -> list[str]:
    """Normalize and segment English or Turkish text."""

    if language not in {"en", "tr"}:
        raise ValueError(f"Unsupported language: {language}")

    text = normalize_text(text)
    text = repair_missing_whitespace(text)

    if not text:
        return []

    if language == "en":
        return [
            sentence.strip()
            for sentence in _EN_SEGMENTER.segment(text)
            if sentence.strip()
        ]

    return _split_turkish(text)
