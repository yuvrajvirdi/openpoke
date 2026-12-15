"""Embedding lookups with a committed cache, so the benchmark re-runs without an API key."""

from __future__ import annotations

import base64
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Sequence

import httpx

MODEL = "openai/text-embedding-3-small"
DIMENSIONS = 256
CACHE = Path(__file__).parent / "cache" / "embeddings.json"

_cache: Dict[str, List[float]] = {}
last_request_seconds: List[float] = []


def _load() -> None:
    if not _cache and CACHE.exists():
        for text, blob in json.loads(CACHE.read_text(encoding="utf-8")).items():
            raw = base64.b64decode(blob)
            _cache[text] = list(struct.unpack(f"<{len(raw) // 2}e", raw))


def _normalize(vector: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def embed(texts: Sequence[str]) -> List[List[float]]:
    _load()
    missing = sorted({t for t in texts if t not in _cache})
    if missing:
        from server.config import get_settings

        key = get_settings().openrouter_api_key
        if not key:
            raise RuntimeError("Embedding not cached and OPENROUTER_API_KEY is not set")
        for start in range(0, len(missing), 200):
            batch = missing[start : start + 200]
            began = time.time()
            response = httpx.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={"Authorization": f"Bearer {key}"},
                json={"model": MODEL, "input": batch, "dimensions": DIMENSIONS},
                timeout=60,
            )
            response.raise_for_status()
            last_request_seconds.append(time.time() - began)
            for item in response.json()["data"]:
                _cache[batch[item["index"]]] = _normalize(item["embedding"])
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps({t: base64.b64encode(struct.pack(f"<{len(v)}e", *v)).decode() for t, v in sorted(_cache.items())}), encoding="utf-8")
        _cache.clear()
        _load()  # use the stored precision, so first and later runs match exactly
    return [_cache[t] for t in texts]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
