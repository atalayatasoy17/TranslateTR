"""Filter aligned English-Turkish sentence pairs."""

import json
from collections import Counter
from dataclasses import asdict

from translatetr.config import PROJECT_ROOT
from translatetr.preprocessing.filtering import (
    FilterConfig,
    get_rejection_reason,
    normalize_for_comparison,
)

INPUT_PATH = PROJECT_ROOT / "data/interim/dergipark/aligned_pairs.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "data/processed/dergipark"

EVALUATION_PATHS = [
    PROJECT_ROOT / "data/evaluation/custom/dev.json",
    PROJECT_ROOT / "data/evaluation/flores_plus/dev.json",
]


def load_evaluation_texts() -> tuple[set[str], set[str]]:
    """Load evaluation texts to prevent data leakage."""

    sources = set()
    references = set()

    for path in EVALUATION_PATHS:
        with path.open(encoding="utf-8") as file:
            samples = json.load(file)

        for sample in samples:
            sources.add(normalize_for_comparison(sample["source"]))

            references.add(normalize_for_comparison(sample["reference"]))

    return sources, references


def main() -> None:
    """Filter aligned pairs and export accepted records."""

    config = FilterConfig()

    evaluation_sources, evaluation_targets = load_evaluation_texts()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "filtered_pairs.jsonl"

    seen_pairs = set()
    rejection_counts = Counter()
    domain_counts = Counter()
    operation_counts = Counter()

    total = 0
    accepted = 0

    with (
        INPUT_PATH.open(encoding="utf-8") as input_file,
        output_path.open("w", encoding="utf-8") as output_file,
    ):
        for line in input_file:
            if not line.strip():
                continue

            record = json.loads(line)
            total += 1

            reason = get_rejection_reason(
                source=record["source"],
                target=record["target"],
                similarity=record["similarity"],
                config=config,
            )

            if reason is not None:
                rejection_counts[reason] += 1
                continue

            source = normalize_for_comparison(record["source"])

            target = normalize_for_comparison(record["target"])

            if source in evaluation_sources or target in evaluation_targets:
                rejection_counts["evaluation_overlap"] += 1
                continue

            pair = (source, target)

            if pair in seen_pairs:
                rejection_counts["duplicate"] += 1
                continue

            seen_pairs.add(pair)

            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

            accepted += 1
            domain_counts[record["domain"]] += 1
            operation_counts[record["operation"]] += 1

    assert accepted + sum(rejection_counts.values()) == total
    assert accepted == len(seen_pairs)
    assert accepted > 0

    report = {
        "config": asdict(config),
        "total_records": total,
        "accepted_pairs": accepted,
        "rejected_records": total - accepted,
        "acceptance_rate": round(accepted / total * 100, 4),
        "rejection_reasons": dict(rejection_counts),
        "domains": dict(domain_counts),
        "operations": dict(operation_counts),
    }

    report_path = OUTPUT_DIR / "filtering_report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=4))
    print("\nDataset:", output_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
