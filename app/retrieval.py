"""Vectorize a small curated knowledge base and retrieve passages with FAISS."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Protocol

import faiss
import numpy as np

STOP_WORDS = frozenset(
    "a an and are as at by can could do does for from how i if in is it me my of on or should the to use was what when where which who why will with would you your best way please tell help".split()
)


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    tags: str
    source: str
    url: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.title} {self.title} {self.tags} {self.text}"


@dataclass(frozen=True)
class Match:
    passage: Passage
    score: float


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


def load_passages(path: Path) -> list[Passage]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    passages = [Passage(**item) for item in raw]
    if not passages or len({p.id for p in passages}) != len(passages):
        raise ValueError("Knowledge base is empty or contains duplicate IDs")
    if any(not p.text.strip() or not p.url.startswith("https://") for p in passages):
        raise ValueError("Each passage requires text and an HTTPS reference")
    return passages


class HashEmbedder:
    """Offline baseline: deterministic lexical vectors, not semantic embeddings."""

    name = "hashed-lexical"
    dimension = 8192

    def encode(self, texts: list[str]) -> np.ndarray:
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]
            # Word features deliberately keep this baseline lightweight.
            for word in words:
                key = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
                result[row, key % self.dimension] += 1
        return result


def normalize(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32).copy(order="C")
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("Embedding model returned malformed vectors")
    faiss.normalize_L2(matrix)
    return matrix


class Retriever:
    def __init__(self, passages: list[Passage], embedder: Embedder, minimum_score: float):
        self.passages = passages
        self.embedder = embedder
        self.minimum_score = minimum_score
        vectors = normalize(embedder.encode([p.indexed_text for p in passages]))
        if len(vectors) != len(passages):
            raise ValueError("Passage and vector counts differ")
        # Cosine similarity = dot product of unit vectors.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, k: int = 3) -> list[Match]:
        vector = normalize(self.embedder.encode([question]))
        if vector.shape != (1, self.index.d):
            raise ValueError("Query embedding dimension differs from index")
        if not np.any(vector):
            return []
        scores, indexes = self.index.search(vector, min(k, len(self.passages)))
        return [
            Match(self.passages[int(row)], float(score))
            for score, row in zip(scores[0], indexes[0])
            if row >= 0 and float(score) >= self.minimum_score
        ]
