import pytest

from translatetr.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
)


def test_project_root_exists():
    assert PROJECT_ROOT.is_dir()


def test_default_config_exists():
    assert DEFAULT_CONFIG_PATH.is_file()


def test_load_default_config():
    config = load_config()

    assert isinstance(config, dict)
    assert config["project"]["name"] == "TranslateTR"
    assert config["translation"]["source_language"] == "en"
    assert config["translation"]["target_language"] == "tr"


def test_missing_config_file(tmp_path):
    missing_file = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_config(missing_file)


def test_empty_config_file(tmp_path):
    config_file = tmp_path / "empty.yaml"

    config_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_file)


def test_invalid_config_structure(tmp_path):
    config_file = tmp_path / "invalid.yaml"

    config_file.write_text(
        "- apple\n- banana\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_config(config_file)


def test_custom_config(tmp_path):
    config_file = tmp_path / "custom.yaml"

    config_file.write_text(
        "model:\n  device: cpu\n  name: test-model\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config["model"]["device"] == "cpu"
    assert config["model"]["name"] == "test-model"


def test_empty_config_mapping(tmp_path):
    config_file = tmp_path / "empty_mapping.yaml"

    config_file.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Configuration file is empty"):
        load_config(config_file)
