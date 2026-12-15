"""Download logic with the network call faked, so CI never touches the internet."""

import pyarrow as pa
import pyarrow.parquet as pq

from gpt2cpu import download


def test_wikitext_saved_as_plain_text(tmp_path, monkeypatch):
    def fake_download(repo, filename, repo_type=None, local_dir=None):
        path = tmp_path / "test.parquet"
        pq.write_table(pa.table({"text": ["", " = Title = \n", " Some text . \n"]}), path)
        return str(path)

    monkeypatch.setattr(download, "hf_hub_download", fake_download)
    out = download.download_wikitext(tmp_path / "raw")
    assert out.read_text() == " = Title = \n Some text . \n"


def test_weights_fetches_config_and_safetensors(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(download, "hf_hub_download", lambda repo, name, **kw: fetched.append(name))
    assert download.download_weights(tmp_path / "w") == tmp_path / "w"
    assert fetched == ["config.json", "model.safetensors"]
