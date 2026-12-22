import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from yaml.nodes import MappingNode

from translatetr.config import PROJECT_ROOT

DEFAULT_GLOSSARY_PATH = PROJECT_ROOT / "configs" / "terminology.yaml"

type Term = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
    ),
]


class UniqueKeyLoader(yaml.SafeLoader):
    """Load YAML mappings without silently overwriting duplicate keys."""

    def construct_mapping(
        self,
        node: MappingNode,
        deep: bool = False,
    ) -> dict:
        self.flatten_mapping(node)

        seen_keys: set[str] = set()

        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)

            if not isinstance(key, str):
                raise ValueError("Glossary YAML keys must be strings.")

            normalized_key = key.strip()

            if normalized_key in seen_keys:
                line = key_node.start_mark.line + 1

                raise ValueError(f"Duplicate YAML key '{key}' at line {line}.")

            seen_keys.add(normalized_key)

        return super().construct_mapping(node, deep=deep)


class GlossaryLanguages(BaseModel):
    """Define source and target languages."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["en"]
    target: Literal["tr"]


class GlossarySettings(BaseModel):
    """Define terminology matching and formatting settings."""

    model_config = ConfigDict(extra="forbid")

    case_sensitive_matching: bool
    preserve_acronyms: bool
    match_whole_terms: bool
    prefer_longest_match: bool

    capitalization: Literal[
        "sentence",
        "preserve",
        "lowercase",
    ]

    suffix_strategy: Literal[
        "prefer_turkish_construction",
        "apostrophe",
        "contextual",
    ]


class DomainTerminology(BaseModel):
    """Represent terminology policies for a single domain."""

    model_config = ConfigDict(extra="forbid")

    preserve: list[Term]

    translate: dict[Term, Term]

    contextual: dict[
        Term,
        Annotated[list[Term], Field(min_length=1)],
    ]

    @model_validator(mode="after")
    def validate_contextual_translations(self) -> Self:
        """Ensure contextual translation alternatives are unique."""

        for term, translations in self.contextual.items():
            normalized = [translation.casefold() for translation in translations]

            if len(normalized) != len(set(normalized)):
                raise ValueError(f"Duplicate contextual translations for '{term}'.")

        return self


class TerminologyGlossary(BaseModel):
    """Represent the complete TranslateTR terminology glossary."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")

    languages: GlossaryLanguages

    settings: GlossarySettings

    domains: dict[Term, DomainTerminology] = Field(min_length=1)

    aliases: dict[
        Term,
        Annotated[list[Term], Field(min_length=1)],
    ] = Field(default_factory=dict)

    @property
    def total_terms(self) -> int:
        """Return the total number of terminology entries."""

        return sum(
            len(domain.preserve) + len(domain.translate) + len(domain.contextual)
            for domain in self.domains.values()
        )

    @property
    def total_aliases(self) -> int:
        """Return the total number of alternative term forms."""

        return sum(len(variants) for variants in self.aliases.values())

    @model_validator(mode="after")
    def validate_term_uniqueness(self) -> Self:
        """Validate canonical terms and their aliases."""

        seen_terms: dict[str, tuple[str, str]] = {}
        canonical_terms: set[str] = set()

        def normalize(term: str) -> str:
            if self.settings.case_sensitive_matching:
                return term

            return term.casefold()

        for domain_name, domain in self.domains.items():
            policies = {
                "preserve": domain.preserve,
                "translate": domain.translate.keys(),
                "contextual": domain.contextual.keys(),
            }

            for policy, terms in policies.items():
                for term in terms:
                    normalized = normalize(term)

                    if normalized in seen_terms:
                        previous_domain, previous_policy = seen_terms[normalized]

                        raise ValueError(
                            f"Duplicate or conflicting term '{term}': "
                            f"{previous_domain}.{previous_policy} "
                            f"and {domain_name}.{policy}"
                        )

                    canonical_terms.add(term)

                    seen_terms[normalized] = (
                        domain_name,
                        policy,
                    )

        for canonical, variants in self.aliases.items():
            if canonical not in canonical_terms:
                raise ValueError(f"Unknown canonical term '{canonical}'.")

            for alias in variants:
                normalized = normalize(alias)

                if normalized in seen_terms:
                    raise ValueError(
                        f"Duplicate or conflicting alias '{alias}' for '{canonical}'."
                    )

                seen_terms[normalized] = (
                    canonical,
                    "alias",
                )

        return self


def load_glossary(
    path: str | Path = DEFAULT_GLOSSARY_PATH,
) -> TerminologyGlossary:
    """Load and validate a terminology glossary from YAML."""

    glossary_path = Path(path)

    if not glossary_path.is_file():
        raise FileNotFoundError(f"Terminology glossary not found: {glossary_path}")

    with glossary_path.open(encoding="utf-8") as file:
        data = yaml.load(file, Loader=UniqueKeyLoader)

    return TerminologyGlossary.model_validate(data)


@dataclass(frozen=True, slots=True)
class TermMatch:
    """Represent a terminology match within a source text."""

    term: str
    matched_text: str
    domain: str
    policy: Literal["preserve", "translate", "contextual"]
    start: int
    end: int


class TerminologyMatcher:
    """Detect technical terminology within English source text."""

    def __init__(self, glossary: TerminologyGlossary) -> None:
        self.glossary = glossary
        self.patterns = self._compile_patterns()

    def _compile_patterns(self) -> list:
        """Compile canonical terms and their aliases into regex patterns."""

        patterns = []

        settings = self.glossary.settings

        flags = 0 if settings.case_sensitive_matching else re.IGNORECASE

        for domain_name, domain in self.glossary.domains.items():
            policies = {
                "preserve": domain.preserve,
                "translate": domain.translate.keys(),
                "contextual": domain.contextual.keys(),
            }

            for policy, terms in policies.items():
                for term in terms:
                    aliases = self.glossary.aliases.get(term, [])

                    variants = [term, *aliases]

                    variants.sort(
                        key=len,
                        reverse=True,
                    )

                    escaped_variants = [re.escape(variant) for variant in variants]

                    alternatives = "|".join(escaped_variants)

                    pattern = f"(?:{alternatives})"

                    if settings.match_whole_terms:
                        pattern = rf"(?<!\w){pattern}(?!\w)"

                    compiled = re.compile(pattern, flags)

                    patterns.append((term, domain_name, policy, compiled))

        return patterns

    @staticmethod
    def _mask_inline_code(text: str) -> str:
        """Mask inline code while preserving character offsets."""

        return re.sub(
            r"`[^`\n]+`",
            lambda match: " " * len(match.group()),
            text,
        )

    def find_matches(self, text: str) -> list[TermMatch]:
        """Find non-overlapping terminology matches."""

        candidates = []

        masked_text = self._mask_inline_code(text)

        for term, domain, policy, pattern in self.patterns:
            for match in pattern.finditer(masked_text):
                candidates.append(
                    TermMatch(
                        term=term,
                        matched_text=match.group(),
                        domain=domain,
                        policy=policy,
                        start=match.start(),
                        end=match.end(),
                    )
                )

        if self.glossary.settings.prefer_longest_match:
            candidates.sort(
                key=lambda item: (
                    -(item.end - item.start),
                    item.start,
                )
            )
        else:
            candidates.sort(key=lambda item: item.start)

        selected = []

        for candidate in candidates:
            overlaps = any(
                candidate.start < existing.end and candidate.end > existing.start
                for existing in selected
            )

            if not overlaps:
                selected.append(candidate)

        return sorted(
            selected,
            key=lambda item: item.start,
        )

    def extract_protected_terms(self, text: str) -> list[str]:
        """Extract unique terms that must remain in English."""

        matches = self.find_matches(text)

        protected_terms = [
            match.term for match in matches if match.policy == "preserve"
        ]

        return list(dict.fromkeys(protected_terms))
