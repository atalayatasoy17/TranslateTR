"""Quality filtering for parallel translation datasets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FilterConfig:
    """Quality thresholds for parallel sentence pairs."""

    min_similarity: float = 0.75
    min_length_ratio: float = 0.5
    max_length_ratio: float = 2.0


def normalize_for_comparison(text: str) -> str:
    """Normalize text for duplicate detection."""

    return " ".join(text.casefold().split())


def get_rejection_reason(
    source: str,
    target: str,
    similarity: float | None,
    config: FilterConfig = FilterConfig(),
) -> str | None:
    """Return the rejection reason or None for accepted pairs."""

    normalized_source = normalize_for_comparison(source)
    normalized_target = normalize_for_comparison(target)

    if not normalized_source or not normalized_target:
        return "empty_text"

    if normalized_source == normalized_target:
        return "identical_text"

    if similarity is None or not -1.00001 <= similarity <= 1.00001:
        return "invalid_similarity"

    if similarity < config.min_similarity:
        return "low_similarity"

    length_ratio = len(normalized_target) / len(normalized_source)

    if not (config.min_length_ratio <= length_ratio <= config.max_length_ratio):
        return "length_ratio"

    return None
