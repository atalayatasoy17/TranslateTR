import pytest

from translatetr.evaluation.metrics import calculate_metrics


@pytest.fixture
def benchmark_results():
    return [
        {
            "source": "Hello",
            "input_tokens": 5,
            "output_tokens": 10,
            "latency_ms": 100,
        },
        {
            "source": "World",
            "input_tokens": 7,
            "output_tokens": 20,
            "latency_ms": 200,
        },
    ]


def test_calculate_metrics(benchmark_results):

    metrics = calculate_metrics(benchmark_results)

    assert metrics["total_translations"] == 2
    assert metrics["mean_latency_ms"] == 150
    assert metrics["median_latency_ms"] == 150
    assert metrics["min_latency_ms"] == 100
    assert metrics["max_latency_ms"] == 200
    assert metrics["p95_latency_ms"] == pytest.approx(195)

    assert metrics["avg_input_tokens"] == 6
    assert metrics["avg_output_tokens"] == 15

    assert metrics["tokens_per_second"] == pytest.approx(100)

    assert metrics["translations_per_second"] == pytest.approx(2 / 0.3)

    assert metrics["characters_per_second"] == pytest.approx(10 / 0.3)


def test_empty_results():

    with pytest.raises(ValueError):
        calculate_metrics([])


@pytest.mark.parametrize("latency", [0, -10, float("nan"), float("inf")])
def test_invalid_latency(latency):

    results = [
        {
            "source": "Hello",
            "input_tokens": 5,
            "output_tokens": 10,
            "latency_ms": latency,
        }
    ]

    with pytest.raises(ValueError):
        calculate_metrics(results)
