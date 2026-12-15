"""Pick the agents shown to the interaction agent.

Combines BM25 on the message, embeddings on the message and BM25 on the recent conversation
with reciprocal rank fusion. Recently used agents fill any empty spots.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from html import unescape
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from ...logging_config import logger
from .roster import AgentRecord

Embedder = Callable[[Sequence[str]], Awaitable[List[List[float]]]]

_CONTEXT_ENTRIES = 8
_CONTEXT_ENTRY_CHARS = 300
_EMBEDDED_QUERY_CHARS = 2000
_FUSION_DEPTH = 50
_FUSION_CONSTANT = 3.0
_ENTRY_PATTERN = re.compile(r"<(user_message|agent_message|poke_reply)\b[^>]*>(.*?)</\1>", re.DOTALL)
_STOP_WORDS = frozenset(
    "a an the is are was were be been do did does to of for in on at and or my me i we you he she it they "
    "them his her our us that this what when where who how if can could would should will with from about "
    "any up out so just get got have has had agent success failed done all set user message reply".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase words without filler words or common endings."""

    cleaned = re.sub(r"'s\b", "", text.lower().replace("’", "'")).replace("&", "")
    words: List[str] = []
    for word in re.findall(r"\w+", cleaned):
        if word in _STOP_WORDS:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[: -len(suffix)]
                break
        words.append(word)
    return words


def agent_text(agent: AgentRecord) -> str:
    return f"{agent.name}: {agent.description}" if agent.description else agent.name


def recent_context(transcript: str) -> str:
    """Text of the last few messages, ignoring internal entries such as <wait>."""

    entries = [unescape(match.group(2)) for match in _ENTRY_PATTERN.finditer(transcript)]
    return " ".join(entry[:_CONTEXT_ENTRY_CHARS] for entry in entries[-_CONTEXT_ENTRIES:])


def rank_by_words(query: str, texts: Sequence[str]) -> List[int]:
    """BM25: shared words count for more when few agents have them. Returns matching positions."""

    terms = set(tokenize(query))
    if not terms or not texts:
        return []
    documents = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(document.values()) for document in documents]
    average = sum(lengths) / len(lengths) or 1.0
    weights: Dict[str, float] = {}
    for term in terms:
        containing = sum(term in document for document in documents)
        weights[term] = math.log(1 + (len(documents) - containing + 0.5) / (containing + 0.5))
    scores = []
    for document, length in zip(documents, lengths):
        normalizer = 1.2 * (0.25 + 0.75 * length / average)
        scores.append(sum(weights[t] * document[t] * 2.2 / (document[t] + normalizer) for t in terms if t in document))
    return [i for i in sorted(range(len(texts)), key=lambda i: -scores[i]) if scores[i] > 0]


def rank_by_vectors(query: Sequence[float], vectors: Sequence[Sequence[float]]) -> List[int]:
    scores = [sum(a * b for a, b in zip(query, vector)) for vector in vectors]
    return sorted(range(len(vectors)), key=lambda i: -scores[i])


def fuse(rankings: Sequence[Sequence[int]]) -> List[int]:
    """Reciprocal rank fusion: reward positions near the top of any ranking."""

    scores: Dict[int, float] = {}
    for ranking in rankings:
        for position, index in enumerate(ranking[:_FUSION_DEPTH]):
            scores[index] = scores.get(index, 0.0) + 1.0 / (_FUSION_CONSTANT + position + 1)
    return sorted(scores, key=lambda index: -scores[index])


async def _rank_by_meaning(query: str, texts: Sequence[str], embed: Optional[Embedder]) -> List[int]:
    if embed is None or not query.strip():
        return []
    try:
        vectors = await embed([query[:_EMBEDDED_QUERY_CHARS], *texts])
    except Exception as exc:
        logger.warning(f"Agent search is continuing without embeddings: {exc}")
        return []
    return rank_by_vectors(vectors[0], vectors[1:])


async def select_agents(
    agents: Sequence[AgentRecord],
    message: str,
    transcript: str = "",
    *,
    limit: int,
    embed: Optional[Embedder] = None,
) -> Tuple[List[AgentRecord], int]:
    """Return up to `limit` agents, most relevant first, and the size of the full roster."""

    total = len(agents)
    if total <= limit:
        return list(agents), total

    texts = [agent_text(agent) for agent in agents]
    order = fuse(
        [
            rank_by_words(message, texts),
            await _rank_by_meaning(message, texts, embed),
            rank_by_words(recent_context(transcript), texts),
        ]
    )
    if len(order) < limit:
        chosen = set(order)
        by_recent_use = sorted(range(total), key=lambda i: agents[i].last_used_at, reverse=True)
        order += [i for i in by_recent_use if i not in chosen]
    return [agents[i] for i in order[:limit]], total


__all__ = ["Embedder", "agent_text", "recent_context", "select_agents"]
