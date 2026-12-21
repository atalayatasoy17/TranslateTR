import torch

MIB = 1024**2


def get_model_memory(model: torch.nn.Module) -> float:
    """Calculate model parameter memory in MiB."""

    total_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )

    return total_bytes / MIB


def get_device_memory(
    device: torch.device,
) -> dict[str, float | None]:
    """Return current GPU memory statistics in MiB."""

    memory = {
        "allocated_mib": None,
        "reserved_mib": None,
        "driver_mib": None,
    }

    if device.type == "mps":
        torch.mps.synchronize()

        memory["allocated_mib"] = torch.mps.current_allocated_memory() / MIB

        memory["driver_mib"] = torch.mps.driver_allocated_memory() / MIB

    elif device.type == "cuda":
        torch.cuda.synchronize(device)

        memory["allocated_mib"] = torch.cuda.memory_allocated(device) / MIB

        memory["reserved_mib"] = torch.cuda.memory_reserved(device) / MIB

    return memory
