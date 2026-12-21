from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "configs"

DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.yaml"

def load_config(
    config_path: str | Path | None = None
) -> dict:
    """Load configuration from a YAML file."""

    path = (
        Path(config_path)
        if config_path is not None
        else DEFAULT_CONFIG_PATH
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Configuration must be a non-empty YAML mapping."
        )

    if not config:
        raise ValueError("Configuration file is empty.")

    return config