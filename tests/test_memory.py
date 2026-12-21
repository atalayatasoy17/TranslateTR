from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from translatetr.utils.memory import (
    get_device_memory,
    get_model_memory,
)


def test_model_memory():

    model = nn.Linear(10, 5, dtype=torch.float32)

    memory = get_model_memory(model)

    expected = ((10 * 5) + 5) * 4 / 1024**2

    assert memory == pytest.approx(expected)


def test_cpu_memory():

    memory = get_device_memory(torch.device("cpu"))

    assert memory["allocated_mib"] is None
    assert memory["reserved_mib"] is None
    assert memory["driver_mib"] is None


def test_mps_memory(monkeypatch):

    monkeypatch.setattr(torch.mps, "synchronize", Mock())

    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 512 * 1024**2)

    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 1024 * 1024**2)

    memory = get_device_memory(torch.device("mps"))

    assert memory["allocated_mib"] == 512
    assert memory["driver_mib"] == 1024
    assert memory["reserved_mib"] is None


def test_cuda_memory(monkeypatch):

    monkeypatch.setattr(torch.cuda, "synchronize", Mock())

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1024 * 1024**2)

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 2048 * 1024**2)

    memory = get_device_memory(torch.device("cuda"))

    assert memory["allocated_mib"] == 1024
    assert memory["reserved_mib"] == 2048
    assert memory["driver_mib"] is None
