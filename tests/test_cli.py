import json

import pytest

from gpt2cpu.__main__ import build_parser, main


def test_env_command_prints_json(capsys):
    main(["env"])
    assert "torch" in json.loads(capsys.readouterr().out)


def test_generate_with_reference(tiny_hf_dir, capsys, monkeypatch):
    # The tiny model's vocabulary is not GPT-2's, so swap in a trivial tokenizer.
    from gpt2cpu import tokenizer

    monkeypatch.setattr(tokenizer, "encode", lambda text: __import__("torch").tensor([1, 2]))
    monkeypatch.setattr(tokenizer, "decode", lambda ids: " ".join(map(str, ids.tolist())))
    main(["generate", "hi", "--weights", str(tiny_hf_dir), "--max-new-tokens", "3"])
    assert len(capsys.readouterr().out.split()) == 5


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["nope"])
