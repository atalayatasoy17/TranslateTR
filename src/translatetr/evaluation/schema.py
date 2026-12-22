import re
from functools import lru_cache
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from translatetr.preprocessing.terminology import (
    TerminologyMatcher,
    load_glossary,
)

type Category = Literal[
    "machine_learning",
    "software_engineering",
    "data_science",
    "academic",
    "general",
]

type Difficulty = Literal[
    "easy",
    "medium",
    "hard",
]

type Origin = Literal[
    "public",
    "custom",
]
type Tag = Literal[
    "technical_terminology",
    "semantic_accuracy",
    "fluency",
    "context_awareness",
    "negation",
    "modality",
    "numerical_accuracy",
    "idiomatic_expression",
    "long_sentence",
    "multi_sentence",
    "mathematical_symbols",
    "code_preservation",
]


@lru_cache(maxsize=1)
def get_terminology_matcher() -> TerminologyMatcher:
    """Return a cached terminology matcher."""

    return TerminologyMatcher(load_glossary())


class EvaluationSample(BaseModel):
    """Represent a single translation evaluation sample."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    id: str = Field(pattern=r"^TR-[0-9]{4}$")

    source: str = Field(min_length=1)
    reference: str = Field(min_length=1)

    category: Category
    difficulty: Difficulty

    protected_terms: list[str] = Field(default_factory=list)
    tags: list[Tag] = Field(default_factory=list)

    origin: Origin

    source_dataset: str | None = Field(default=None, min_length=1)
    source_id: str | None = Field(default=None, min_length=1)
    source_version: str | None = Field(default=None, min_length=1)

    @field_validator("protected_terms")
    @classmethod
    def validate_protected_terms(cls, terms: list[str]) -> list[str]:
        """Ensure protected terms are non-empty and unique."""

        if any(not term.strip() for term in terms):
            raise ValueError("Protected terms cannot be empty.")

        normalized_terms = [term.casefold() for term in terms]

        if len(normalized_terms) != len(set(normalized_terms)):
            raise ValueError("Protected terms must be unique.")

        return terms

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, tags: list[Tag]) -> list[Tag]:
        """Ensure evaluation tags are unique."""

        if len(tags) != len(set(tags)):
            raise ValueError("Tags must be unique.")

        return tags

    @model_validator(mode="after")
    def validate_terms_in_source(self) -> Self:
        """Validate protected terms including glossary aliases."""

        detected_terms: set[str] | None = None

        for term in self.protected_terms:
            pattern = rf"(?<!\w){re.escape(term)}(?!\w)"

            if re.search(pattern, self.source, flags=re.IGNORECASE):
                continue

            if detected_terms is None:
                matcher = get_terminology_matcher()

                detected_terms = {
                    matched_term.casefold()
                    for matched_term in matcher.extract_protected_terms(self.source)
                }

            if term.casefold() not in detected_terms:
                raise ValueError(
                    f"Protected term '{term}' was not found in the source text."
                )

        return self

    @model_validator(mode="after")
    def validate_source_metadata(self) -> Self:
        """Validate metadata for public and custom samples."""

        metadata = (
            self.source_dataset,
            self.source_id,
            self.source_version,
        )

        if self.origin == "public" and any(value is None for value in metadata):
            raise ValueError(
                "Public samples require source_dataset, source_id and source_version."
            )

        if self.origin == "custom" and any(value is not None for value in metadata):
            raise ValueError("Custom samples must not contain public dataset metadata.")

        return self
