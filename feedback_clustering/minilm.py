"""Local embeddings with all-MiniLM-L6-v2, on the CPU, with no API key.

Needs the `minilm` extra. The first use downloads the model (80 MB) into the cache
folder; later uses need no network.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import tarfile
import tempfile
import threading
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

# The ONNX build that Chroma publishes, which is also what its own library downloads.
MODEL_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
FILES = ("model.onnx", "tokenizer.json")
MAX_TOKENS = 256  # what the model was made for; the rest of a longer text is not read


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "feedback-clustering" / "all-MiniLM-L6-v2"


class MiniLmEmbedder:
    """An `EmbedFn`: `await embedder(text)` gives a unit vector of 384 numbers.

    The model is mostly for English, and reads about the first 200 words of a text.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self._lock = threading.Lock()
        self._model: tuple[Tokenizer, onnxruntime.InferenceSession] | None = None

    async def __call__(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self.embed, [text]))[0].tolist()

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embed many texts at once: one row for each text."""
        if not texts:
            return np.empty((0, 384))
        tokenizer, session = self._load()
        rows = []
        for i in range(0, len(texts), batch_size):
            batch = tokenizer.encode_batch(texts[i : i + batch_size])
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            rows.append(mean_pool(session.run(None, inputs)[0], mask))
        return np.concatenate(rows)

    def _load(self) -> tuple[Tokenizer, onnxruntime.InferenceSession]:
        with self._lock:  # the pipeline embeds many texts at once: load one time only
            if self._model is None:
                fetch_model(self.cache_dir)
                tokenizer = Tokenizer.from_file(str(self.cache_dir / "tokenizer.json"))
                tokenizer.enable_truncation(MAX_TOKENS)
                tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
                session = onnxruntime.InferenceSession(
                    str(self.cache_dir / "model.onnx"), providers=["CPUExecutionProvider"]
                )
                self._model = (tokenizer, session)
            return self._model


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average the token vectors of each text, leave out the padding, and scale to length 1."""
    pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)


def fetch_model(cache_dir: Path, url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> None:
    """Download the model into `cache_dir` unless it is there. Raise ValueError on a wrong checksum."""
    if all((cache_dir / name).exists() for name in FILES):
        return
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = response.read()
    found = hashlib.sha256(archive).hexdigest()
    if found != sha256:
        raise ValueError(f"the model from {url} has checksum {found}, expected {sha256}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for name in FILES:
            member = tar.extractfile(f"onnx/{name}")
            if member is None:
                raise ValueError(f"the model archive has no {name}")
            # Rename at the end, so that a stopped download never leaves half a file.
            with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as part:
                part.write(member.read())
            os.replace(part.name, cache_dir / name)
