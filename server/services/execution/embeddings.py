"""Embeddings for agent search, cached on disk so each agent is only embedded once."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ...config import get_settings
from ...logging_config import logger
from ...openrouter_client import request_embeddings
from .selection import Embedder

_BATCH_SIZE = 200
_DIMENSIONS = 256


class EmbeddingCache:
    """Embeds texts through OpenRouter. The first text is the query, which is never stored."""

    def __init__(self, path: Path, model: str):
        self._path = path
        self._model = model
        self._vectors: Optional[Dict[str, List[float]]] = None

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._model}:{_DIMENSIONS}:{text}".encode("utf-8")).hexdigest()[:24]

    def _load(self) -> Dict[str, List[float]]:
        if self._vectors is None:
            try:
                self._vectors = json.loads(self._path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                self._vectors = {}
            except Exception as exc:
                logger.warning(f"Rebuilding unreadable embedding cache: {exc}")
                self._vectors = {}
        return self._vectors

    def _save(self) -> None:
        temp_path = self._path.with_suffix(".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_text(json.dumps(self._vectors), encoding="utf-8")
            os.replace(temp_path, self._path)
        except OSError as exc:
            logger.warning(f"Failed to save embedding cache: {exc}")

    async def _request(self, texts: List[str]) -> List[List[float]]:
        vectors = await request_embeddings(model=self._model, texts=texts, dimensions=_DIMENSIONS)
        out = []
        for vector in vectors:
            norm = math.sqrt(sum(x * x for x in vector)) or 1.0
            out.append([round(x / norm, 5) for x in vector])
        return out

    async def __call__(self, texts: Sequence[str]) -> List[List[float]]:
        query, documents = texts[0], texts[1:]
        cache = self._load()
        missing = list(dict.fromkeys(text for text in documents if self._key(text) not in cache))

        query_vector: List[float] = []
        for start in range(0, max(1, len(missing)), _BATCH_SIZE):
            batch = missing[start : start + _BATCH_SIZE]
            vectors = await self._request(([query] if start == 0 else []) + batch)
            if start == 0:
                query_vector, vectors = vectors[0], vectors[1:]
            if batch:
                cache.update(zip((self._key(text) for text in batch), vectors))
                self._save()
        return [query_vector, *(cache[self._key(text)] for text in documents)]

    def clear(self) -> None:
        self._vectors = {}
        self._path.unlink(missing_ok=True)


_CACHE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "execution_agents" / "embeddings.json"
_cache: Optional[EmbeddingCache] = None


def get_embedding_cache() -> EmbeddingCache:
    global _cache
    if _cache is None:
        _cache = EmbeddingCache(_CACHE_PATH, get_settings().embedding_model)
    return _cache


def get_embedder() -> Optional[Embedder]:
    """The configured embedder, or None when OPENPOKE_EMBEDDING_MODEL=off."""

    return None if get_settings().embedding_model.lower() == "off" else get_embedding_cache()
