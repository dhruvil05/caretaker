"""A deterministic stand-in for the embedding model, so tests never download it.

Bag of words hashed into the model's 384 dimensions: texts that share words
are close. Enough to test indexing, search and recall plumbing."""

import hashlib
import re

import numpy as np

from caretaker.storage import embedder as emb


class WordEmbedder:
    def encode(self, texts, batch_size=32):
        out = np.zeros((len(texts), emb.DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % emb.DIM] += 1.0
            norm = np.linalg.norm(out[i])
            out[i] = out[i] / norm if norm else out[i]
        return out
