import hashlib
import io
import os
import tarfile

import numpy as np
import pytest

from feedback_clustering import minilm
from feedback_clustering.cluster_pipeline import ClusterConfig, ClusterItem, run_clustering
from feedback_clustering.minilm import MiniLmEmbedder, fetch_model, mean_pool


@pytest.fixture
def archive(tmp_path):
    """A small archive in the shape of the published one: (url, checksum)."""
    path = tmp_path / "onnx.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name in ("model.onnx", "tokenizer.json", "vocab.txt"):
            info = tarfile.TarInfo(f"onnx/{name}")
            info.size = len(name)
            tar.addfile(info, io.BytesIO(name.encode()))
    return path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest()


def test_fetch_keeps_only_the_files_it_needs(tmp_path, archive):
    fetch_model(tmp_path / "cache", *archive)
    assert {p.name: p.read_text() for p in (tmp_path / "cache").iterdir()} == {
        "model.onnx": "model.onnx",
        "tokenizer.json": "tokenizer.json",
    }


def test_fetch_refuses_a_wrong_checksum(tmp_path, archive):
    with pytest.raises(ValueError, match="checksum"):
        fetch_model(tmp_path / "cache", archive[0], "0" * 64)
    assert not (tmp_path / "cache").exists()


def test_fetch_uses_the_cache(tmp_path, archive):
    fetch_model(tmp_path / "cache", *archive)
    fetch_model(tmp_path / "cache", "file:///no/such/file")


def test_mean_pool_ignores_padding_and_gives_unit_vectors():
    hidden = np.array([[[3.0, 0.0], [0.0, 4.0], [99.0, 99.0]]])
    assert mean_pool(hidden, np.array([[1, 1, 0]])) == pytest.approx(np.array([[0.6, 0.8]]))


def test_no_texts_needs_no_model(monkeypatch):
    monkeypatch.setattr(minilm, "fetch_model", lambda *_: pytest.fail("downloaded"))
    assert MiniLmEmbedder().embed([]).shape == (0, 384)


@pytest.mark.skipif(not os.environ.get("RUN_MODEL_TESTS"), reason="downloads the model (80 MB)")
async def test_real_model_puts_the_same_meaning_together():
    embedder = MiniLmEmbedder()
    refund, money, guide = embedder.embed(["They refused to refund me", "I want my money back", "The guide was rude"])
    assert refund @ money > refund @ guide + 0.3
    # The same text gives the same vector alone, in a batch with padding, and through the port.
    assert await embedder("I want my money back") == pytest.approx(money.tolist(), abs=1e-5)
    assert len(await embedder("word " * 5000)) == 384

    async def fetch(_selector):
        return [ClusterItem(i, t) for i, t in enumerate(["refund me", "money back", "rude guide", "guide shouted"])]

    async def llm(prompt, _schema=None):
        return '{"label": "Refunds"}' if "money back" in prompt.split("For contrast")[0] else '{"label": "Guides"}'

    result = await run_clustering(ClusterConfig(strategy="kmeans_name", k=2), fetch=fetch, embed=embedder, llm=llm)
    assert [a["theme"] for a in result.assignments] == ["Refunds", "Refunds", "Guides", "Guides"]
