"""Candidate ways to decide which agents the Interaction Agent sees.

Each strategy takes (case, world) and returns agent names, best first.
"""

from __future__ import annotations

import math
import random
from datetime import timedelta
from typing import Callable, Dict, List, Tuple

from server.services.execution.selection import fuse, rank_by_vectors, rank_by_words, recent_context

from .dataset import NOW, AgentSpec, Case, World, render_transcript
from .embeddings import cosine, embed

Strategy = Callable[[Case, World], List[str]]


def doc(agent: AgentSpec) -> str:
    return f"{agent.name}: {agent.description}"


def _by_words(query: str, world: World) -> List[int]:
    return rank_by_words(query, [doc(a) for a in world.agents])


def _by_meaning(query: str, world: World) -> List[int]:
    return rank_by_vectors(embed([query])[0], embed([doc(a) for a in world.agents]))


def _by_recent_use(world: World) -> List[int]:
    return sorted(range(len(world.agents)), key=lambda i: world.last_used[world.agents[i].name], reverse=True)


def _names(order: List[int], world: World) -> List[str]:
    return [world.agents[i].name for i in order]


def full_roster(case, world):
    return [a.name for a in world.agents]


def archive_30_days(case, world):
    return [n for n in recency(case, world) if world.last_used[n] > NOW - timedelta(days=30)]


def recency(case, world):
    return _names(_by_recent_use(world), world)


def keyword(case, world):
    return _names(_by_words(case.message, world), world)


def semantic(case, world):
    return _names(_by_meaning(case.message, world), world)


def semantic_with_context(case, world):
    return _names(_by_meaning(f"{recent_context(render_transcript(case))} {case.message}", world), world)


_clusters: Dict[Tuple[str, ...], list] = {}


def clustering(case, world):
    """k-means over agent embeddings; show every agent in the closest group."""

    key = tuple(a.name for a in world.agents)
    if key not in _clusters:
        vectors = embed([doc(a) for a in world.agents])
        rng = random.Random(0)
        centers = rng.sample(vectors, max(1, round(math.sqrt(len(vectors)))))
        for _ in range(15):
            groups: List[List[int]] = [[] for _ in centers]
            for i, v in enumerate(vectors):
                groups[max(range(len(centers)), key=lambda c: cosine(v, centers[c]))].append(i)
            centers = [[sum(vectors[i][d] for i in g) / len(g) for d in range(len(vectors[0]))] if g else c for g, c in zip(groups, centers)]
        _clusters[key] = [(c, [key[i] for i in g]) for c, g in zip(centers, groups) if g]
    query = embed([case.message])[0]

    def closeness(c):
        return cosine(query, c) / (math.sqrt(cosine(c, c)) or 1.0)

    return max(_clusters[key], key=lambda item: closeness(item[0]))[1]


def combined_from(*signals: str) -> Strategy:
    """Fuse any subset of signals, to see what each one contributes."""

    def run(case, world):
        rankings = {
            "words": lambda: _by_words(case.message, world),
            "meaning": lambda: _by_meaning(case.message, world),
            "conversation": lambda: _by_words(recent_context(render_transcript(case)), world),
            "recent use": lambda: _by_recent_use(world),
        }
        return _names(fuse([rankings[signal]() for signal in signals]), world)

    return run
