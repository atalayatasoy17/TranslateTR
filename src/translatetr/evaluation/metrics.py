import math

import numpy as np


def calculate_metrics(results: list[dict]) -> dict:
    """Calculate performance metrics from benchmark results."""

    if not results:
        raise ValueError("Benchmark results cannot be empty.")

    latencies = [result["latency_ms"] for result in results]

    if any(not math.isfinite(latency) or latency <= 0 for latency in latencies):
        raise ValueError("Latency must be finite and positive.")

    total_time = sum(latencies) / 1000

    total_translations = len(results)

    total_input_tokens = sum(result["input_tokens"] for result in results)

    total_output_tokens = sum(result["output_tokens"] for result in results)

    total_characters = sum(len(result["source"]) for result in results)

    return {
        "total_translations": total_translations,
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "min_latency_ms": min(latencies),
        "max_latency_ms": max(latencies),
        "avg_input_tokens": (total_input_tokens / total_translations),
        "avg_output_tokens": (total_output_tokens / total_translations),
        "tokens_per_second": (total_output_tokens / total_time),
        "translations_per_second": (total_translations / total_time),
        "characters_per_second": (total_characters / total_time),
    }
