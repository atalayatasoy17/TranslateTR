import pytest
import torch

from translatetr.utils.device import get_device


def test_cpu_device():
    assert get_device("cpu") == torch.device("cpu")


def test_invalid_device():
    with pytest.raises(ValueError, match="Unsupported device"):
        get_device("invalid")


def test_device_normalization():
    assert get_device("  CPU  ") == torch.device("cpu")


@pytest.mark.parametrize(
    "cuda_available, mps_available, expected",
    [
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_auto_device(monkeypatch, cuda_available, mps_available, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_available)

    assert get_device() == torch.device(expected)


@pytest.mark.parametrize("device_name", ["cuda", "mps"])
def test_available_device(monkeypatch, device_name):
    backend = torch.cuda if device_name == "cuda" else torch.backends.mps
    monkeypatch.setattr(backend, "is_available", lambda: True)

    assert get_device(device_name) == torch.device(device_name)


@pytest.mark.parametrize("device_name", ["cuda", "mps"])
def test_unavailable_device(monkeypatch, device_name):
    backend = torch.cuda if device_name == "cuda" else torch.backends.mps
    monkeypatch.setattr(backend, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="not available"):
        get_device(device_name)
