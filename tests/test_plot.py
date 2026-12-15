import pytest

from gpt2cpu.plot import plot_latency_by_position
from gpt2cpu.stats import write_results


def test_plot_writes_png(tmp_path):
    rows = [
        {"variant": "naive", "per_token_ms": [10, 12, 14, 16]},
        {"variant": "kv-cache", "per_token_ms": [10, 10, 10, 10]},
    ]
    results = write_results(tmp_path / "r.json", rows, env={})
    out = plot_latency_by_position(results, tmp_path / "chart.png")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_needs_per_token_rows(tmp_path):
    results = write_results(tmp_path / "r.json", [{"variant": "naive"}], env={})
    with pytest.raises(ValueError):
        plot_latency_by_position(results, tmp_path / "chart.png")
