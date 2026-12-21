import time
from collections.abc import Callable

import torch


def synchronize_device(device: torch.device) -> None:
    """Wait for pending GPU operations to complete."""

    if device.type == "mps":
        torch.mps.synchronize()

    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def run_benchmark(
    translate_fn: Callable[[str], dict],
    samples: list[dict],
    device: torch.device,
    num_runs: int = 5,
    warmup_runs: int = 3,
) -> list[dict]:
    """Benchmark a translation function on evaluation samples."""

    if not samples:
        raise ValueError("Evaluation samples cannot be empty.")

    if num_runs < 1:
        raise ValueError("num_runs must be at least 1.")

    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative.")

    results = []

    warmup_text = samples[0]["source"]

    for _ in range(warmup_runs):
        translate_fn(warmup_text)

    synchronize_device(device)

    for run in range(1, num_runs + 1):
        for sample in samples:
            synchronize_device(device)

            start_time = time.perf_counter()

            output = translate_fn(sample["source"])

            synchronize_device(device)

            latency = time.perf_counter() - start_time

            results.append(
                {
                    "id": sample["id"],
                    "category": sample["category"],
                    "run": run,
                    "source": sample["source"],
                    "translation": output["translation"],
                    "input_tokens": output["input_tokens"],
                    "output_tokens": output["output_tokens"],
                    "latency_ms": latency * 1000,
                    "tokens_per_second": (output["output_tokens"] / latency),
                }
            )

    return results
