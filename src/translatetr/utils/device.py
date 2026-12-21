import torch


def get_device(device: str = "auto") -> torch.device:
    """Select a PyTorch device based on user preference and availability."""

    device = device.lower().strip()

    if device == "auto":

        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if device == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        return torch.device("cuda")

    if device == "mps":

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available.")

        return torch.device("mps")

    if device == "cpu":
        return torch.device("cpu")

    raise ValueError(
        f"Unsupported device: {device}. "
        "Choose from: auto, cuda, mps, cpu."
    )