import csv
import json

from translatetr.config import PROJECT_ROOT


def main() -> None:
    """Export baseline evaluation samples to JSON."""

    source_path = PROJECT_ROOT / "experiments" / "01_opus_mt" / "translations.csv"

    output_path = PROJECT_ROOT / "data" / "evaluation" / "baseline_samples.json"

    samples = []

    with source_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            samples.append(
                {
                    "id": int(row["id"]),
                    "category": row["category"],
                    "source": row["source"],
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(samples, file, ensure_ascii=False, indent=4)

    print(f"Total samples: {len(samples)}")
    print(f"Dataset saved to: {output_path}")


if __name__ == "__main__":
    main()
