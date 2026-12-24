"""Pilot LLM-assisted terminology editing on real academic data."""

import json
import random
import time

from translatetr.config import PROJECT_ROOT
from translatetr.evaluation.preservation import evaluate_terminology
from translatetr.preprocessing.terminology import (
    TerminologyMatcher,
    load_glossary,
)
from translatetr.preprocessing.terminology_editor import TerminologyEditor

INPUT_PATH = PROJECT_ROOT / "data/processed/dergipark/filtered_pairs.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "data/interim/dergipark"

SAMPLE_SIZE = 20
SEED = 42


def select_samples(
    candidates: list[dict],
    size: int,
) -> list[dict]:
    """Select diverse terminology examples reproducibly."""

    rng = random.Random(SEED)

    shuffled = candidates.copy()
    rng.shuffle(shuffled)

    selected = []
    covered_terms = set()

    for record in shuffled:
        terms = set(record["protected_terms"])

        if terms - covered_terms:
            selected.append(record)
            covered_terms.update(terms)

        if len(selected) == size:
            return selected

    remaining = [record for record in shuffled if record not in selected]

    selected.extend(remaining[: size - len(selected)])

    return selected


def main() -> None:
    """Run the terminology editing pilot."""

    matcher = TerminologyMatcher(load_glossary())
    editor = TerminologyEditor()

    candidates = []

    with INPUT_PATH.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            terms = matcher.extract_protected_terms(record["source"])

            if not terms:
                continue

            record["protected_terms"] = terms
            candidates.append(record)

    samples = select_samples(candidates, SAMPLE_SIZE)

    print("Terminology candidates:", len(candidates))
    print("Pilot samples:", len(samples))

    assert len(samples) == SAMPLE_SIZE

    results = []

    total_expected = 0
    total_before = 0
    total_after = 0

    start = time.perf_counter()

    for index, sample in enumerate(samples, start=1):
        source = sample["source"]
        target = sample["target"]
        terms = sample["protected_terms"]

        result = editor.edit(
            source=source,
            target=target,
            protected_terms=terms,
        )

        revised = result.translation

        before = evaluate_terminology(
            prediction=target,
            protected_terms=terms,
        )

        after = evaluate_terminology(
            prediction=revised,
            protected_terms=terms,
        )

        total_expected += len(before.expected_terms)
        total_before += len(before.preserved_terms)
        total_after += len(after.preserved_terms)

        results.append(
            {
                "document_id": sample["document_id"],
                "alignment_index": sample["alignment_index"],
                "domain": sample["domain"],
                "source": source,
                "original_target": target,
                "revised_target": revised,
                "protected_terms": terms,
                "missing_before": before.missing_terms,
                "missing_after": after.missing_terms,
                "modified": target != revised,
            }
        )

        print(f"\n{'=' * 80}")
        print(f"Sample: {index}/{SAMPLE_SIZE}")
        print("Domain:", sample["domain"])
        print("Terms:", terms)
        print("Source:", source)
        print("Before:", target)
        print("After:", revised)
        print("Missing terms:", after.missing_terms)

    elapsed = time.perf_counter() - start

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "terminology_pilot.json"

    output_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    modified_count = sum(record["modified"] for record in results)

    print("\n" + "=" * 60)
    print("TERMINOLOGY EDITING PILOT SUMMARY")
    print("=" * 60)

    print("Samples:", len(results))
    print("Modified:", modified_count)
    print("Unchanged:", len(results) - modified_count)
    print("Expected terms:", total_expected)
    print("Preserved before:", total_before)
    print("Preserved after:", total_after)

    print(f"TPR before: {total_before / total_expected * 100:.2f}%")

    print(f"TPR after: {total_after / total_expected * 100:.2f}%")

    print(f"Elapsed time: {elapsed:.2f} seconds")
    print(f"Average latency: {elapsed / len(results):.2f} seconds")
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
