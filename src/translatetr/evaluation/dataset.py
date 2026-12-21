import json
from pathlib import Path

from translatetr.config import PROJECT_ROOT

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "evaluation" / "baseline_samples.json"


def load_evaluation_dataset(
    dataset_path: str | Path | None = None,
) -> list[dict]:
    """Load and validate a translation evaluation dataset."""

    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        samples = json.load(file)

    validate_dataset(samples)

    return samples


def validate_dataset(samples: list[dict]) -> None:
    """Validate dataset structure and required fields."""

    if not isinstance(samples, list) or not samples:
        raise ValueError("Dataset must be a non-empty list.")

    required_fields = {"id", "category", "source"}

    seen_ids = set()

    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"Sample at index {index} must be a dictionary.")

        missing_fields = required_fields - sample.keys()

        if missing_fields:
            raise ValueError(f"Sample {index} missing fields: {sorted(missing_fields)}")

        sample_id = sample["id"]

        if type(sample_id) is not int or sample_id < 1:
            raise ValueError(f"Invalid sample ID at index {index}.")

        if sample_id in seen_ids:
            raise ValueError(f"Duplicate ID: {sample_id}")

        seen_ids.add(sample_id)

        for field in ("source", "category"):
            value = sample[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {field} in sample {sample_id}.")
