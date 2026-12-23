import torch

from gpt2cpu.bench import run_all, run_variant, time_decode
from gpt2cpu.config import TINY
from gpt2cpu.report import results_table, write_report
from gpt2cpu.stats import read_results
from gpt2cpu.variants import VARIANTS, build
from gpt2cpu.weights import random_state

SMALL = {"prefill_lens": [4, 8], "decode_prompt_len": 4, "new_tokens": 6, "warmup": 0, "runs": 2}


def test_timed_decode_gives_the_same_tokens_as_generate():
    state = random_state(TINY)
    prompt = torch.tensor([1, 2, 3])
    for name in VARIANTS:
        variant, model = build(name, TINY, state)
        tokens, per_token = time_decode(variant, model, prompt, 7)
        assert torch.equal(tokens, variant.generate(model, prompt, 7))
        assert len(per_token) == 7 and all(t > 0 for t in per_token)


def test_run_variant_row_has_every_metric():
    row = run_variant("kv-cache", TINY, random_state(TINY), **SMALL)
    assert set(row["prefill_ms"]) == {"4", "8"}
    assert len(row["per_token_ms"]) == 6
    for key in ("decode_tok_s", "model_mb", "process_memory_mb", "kv_cache_mb"):
        assert row[key] > 0


def test_run_all_tiny_end_to_end(tmp_path):
    # Runs real subprocesses, exactly as on a laptop, but on the tiny random model.
    out = run_all(["naive", "int8-torch"], tiny=True, out_dir=tmp_path, runs=1, warmup=0)
    data = read_results(out)
    assert [r["variant"] for r in data["rows"]] == ["naive", "int8-torch"]
    assert data["environment"]["tiny"] is True
    assert all("memory_mb" in r for r in data["rows"])
    assert "| A. naive fp32 |" in results_table(data)


def test_write_report(tmp_path):
    run_all(list(VARIANTS), tiny=True, out_dir=tmp_path, runs=1, warmup=0)
    (tmp_path / "benchmark-tiny.json").rename(tmp_path / "benchmark.json")
    md = write_report(tmp_path, tmp_path / "img")
    assert "D. KV-cache + PyTorch int8" in md.read_text()
    assert (tmp_path / "img" / "latency_by_position.png").exists()
    assert (tmp_path / "img" / "speed_and_size.png").exists()
