import pytest

from gpt2cpu.stats import environment, read_results, summarise, write_results


def test_summarise_median_and_iqr():
    s = summarise([1, 2, 3, 4, 100])
    assert s["n"] == 5
    assert s["median"] == 3
    assert s["iqr"] == 2  # q3=4, q1=2: the 100 ms outlier does not move it


def test_summarise_rejects_empty():
    with pytest.raises(ValueError):
        summarise([])


def test_environment_records_what_matters():
    env = environment()
    for key in ("cpu", "os", "torch", "torch_threads", "timestamp"):
        assert env[key]


def test_results_round_trip(tmp_path):
    rows = [{"variant": "naive", "decode_tok_s": 12.5}]
    path = write_results(tmp_path / "r.json", rows, env={"cpu": "test"})
    assert read_results(path) == {"environment": {"cpu": "test"}, "rows": rows}


def test_windows_11_is_named_from_its_build_number(monkeypatch):
    import platform

    from gpt2cpu import stats

    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "release", lambda: "10")
    monkeypatch.setattr(platform, "version", lambda: "10.0.26300")
    assert stats.os_name() == "Windows 11 (build 26300)"
