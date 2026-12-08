"""
storage/embedder.py — on-device text embeddings for semantic search.

Runs all-MiniLM-L6-v2 with ONNX Runtime: the same model and pooling as
sentence-transformers (identical vectors), but it loads in about half a second
and needs no PyTorch. The model (~90 MB) is downloaded once from Hugging Face
at a pinned revision and checked against SHA-256 hashes before it is used.
Until it is there — or when `semantic_search` is false — Caretaker uses keyword
search. No memory text ever leaves the device: only the model is downloaded.
"""

import hashlib
import logging
import os
import threading
import urllib.request
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_ID = f"{MODEL_NAME}@onnx"          # stored with each vector; a new model means re-indexing
DIM = 384
MAX_TOKENS = 256                           # same limit as sentence-transformers for this model
_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_BASE_URL = f"https://huggingface.co/sentence-transformers/{MODEL_NAME}/resolve/{_REVISION}/"
# local name → (path in the repository, size in bytes, SHA-256)
FILES = {
    "model.onnx": ("onnx/model.onnx", 90405214,
                   "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"),
    "tokenizer.json": ("tokenizer.json", 466247,
                       "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
}


def enabled(config: Optional[dict] = None) -> bool:
    """Semantic search is on unless the config says `"semantic_search": false`."""
    if config is None:
        from caretaker.paths import load_config
        config = load_config()
    from caretaker.paths import setting_on
    return setting_on(config, "semantic_search")


def model_dir(config: Optional[dict] = None) -> Path:
    """<data_dir>/cache/models/..., or CARETAKER_MODELS_DIR/... (the Docker image ships the model there)."""
    from caretaker.paths import MODELS_DIR_ENV, cache_dir
    base = os.environ.get(MODELS_DIR_ENV, "").strip()
    root = Path(base) if base else cache_dir(config) / "models"
    return root / f"{MODEL_NAME}-{_REVISION[:8]}"


def model_ready(config: Optional[dict] = None) -> bool:
    folder = model_dir(config)
    return all((folder / name).is_file() and (folder / name).stat().st_size == size
               for name, (_, size, _) in FILES.items())


def download_model(config: Optional[dict] = None, timeout: float = 60.0) -> Path:
    """Fetch any missing model file, verify its hash, then move it into place.
    Raises on any failure; a partial download never ends up in the model folder."""
    folder = model_dir(config)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, size, sha256) in FILES.items():
        target = folder / name
        if target.is_file() and target.stat().st_size == size:
            continue
        partial = folder / f"{name}.part"
        digest = hashlib.sha256()
        request = urllib.request.Request(_BASE_URL + remote, headers={"User-Agent": "caretaker-mcp"})
        with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as out:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            partial.unlink(missing_ok=True)
            raise ValueError(f"{name}: downloaded file does not match the expected SHA-256")
        os.replace(partial, target)
        logger.info(f"[Embedder] Downloaded {name} ({size / 1e6:.0f} MB)")
    return folder


class Embedder:
    """Turns texts into normalised 384-dimension vectors. Thread-safe."""

    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
        options.log_severity_level = 3          # errors only, and never on stdout
        self._session = ort.InferenceSession(str(folder / "model.onnx"), options,
                                             providers=["CPUExecutionProvider"])
        self._needs_type_ids = any(i.name == "token_type_ids" for i in self._session.get_inputs())
        self._lock = threading.Lock()           # the tokenizer's padding state is shared

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        out = np.empty((len(texts), DIM), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            batch = [t or " " for t in texts[start:start + batch_size]]
            with self._lock:
                encoded = self._tokenizer.encode_batch(batch)
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if self._needs_type_ids:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feed)[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            out[start:start + len(batch)] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return out


def load(config: Optional[dict] = None) -> Optional[Embedder]:
    """The embedder if the model is on disk (never downloads), else None."""
    if not model_ready(config):
        return None
    return Embedder(model_dir(config))
