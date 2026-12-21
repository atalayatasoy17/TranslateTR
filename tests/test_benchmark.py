from unittest.mock import Mock

import pytest
import torch

from translatetr.evaluation.benchmark import run_benchmark, synchronize_device


@pytest.fixture
def sample_dataset():
    return [
        {
            "id": 1,
            "category": "General",
            "source": "Hello world.",
        },
        {
            "id": 2,
            "category": "Technical",
            "source": "Machine learning is useful.",
        },
    ]


def mock_translate(text: str) -> dict:
    return {
        "translation": f"Translated: {text}",
        "input_tokens": 5,
        "output_tokens": 6,
    }


def test_run_benchmark(sample_dataset):

    results = run_benchmark(
        translate_fn=mock_translate,
        samples=sample_dataset,
        device=torch.device("cpu"),
        num_runs=3,
        warmup_runs=1,
    )

    assert len(results) == 6

    assert results[0]["id"] == 1

    assert results[0]["input_tokens"] == 5

    assert results[0]["output_tokens"] == 6

    assert results[0]["latency_ms"] > 0

    assert results[0]["tokens_per_second"] > 0


def test_empty_samples():

    with pytest.raises(ValueError):
        run_benchmark(
            translate_fn=mock_translate,
            samples=[],
            device=torch.device("cpu"),
        )


def test_invalid_num_runs(sample_dataset):

    with pytest.raises(ValueError):
        run_benchmark(
            translate_fn=mock_translate,
            samples=sample_dataset,
            device=torch.device("cpu"),
            num_runs=0,
        )


def test_invalid_warmup_runs(sample_dataset):

    with pytest.raises(ValueError):
        run_benchmark(
            translate_fn=mock_translate,
            samples=sample_dataset,
            device=torch.device("cpu"),
            warmup_runs=-1,
        )


def test_mps_synchronization(monkeypatch):

    mock_sync = Mock()

    monkeypatch.setattr(torch.mps, "synchronize", mock_sync)

    synchronize_device(torch.device("mps"))

    mock_sync.assert_called_once_with()


def test_cuda_synchronization(monkeypatch):

    mock_sync = Mock()

    monkeypatch.setattr(torch.cuda, "synchronize", mock_sync)

    device = torch.device("cuda")

    synchronize_device(device)

    mock_sync.assert_called_once_with(device)
