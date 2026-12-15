"""Step 1: does the right agent make the list? Free to run; embeddings come from the cache.

    python -m evals.run_retrieval              final results on the held-out test set
    python -m evals.run_retrieval --split dev  the set used for choosing and tuning
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

from server.agents.interaction_agent.agent import render_agents
from server.services.execution.roster import AgentRecord
from server.services.execution.selection import select_agents

from . import strategies as S
from .dataset import Case, World, build_cases, build_world, render_transcript
from .embeddings import embed

LIMIT = 12
# Measured with Sonnet 5.5: comparing real token counts for short and long agent lists gives about
# 2.1 characters per token, and everything in a request apart from the list is about 4,500 tokens.
CHARS_PER_TOKEN = 2.1
REST_OF_REQUEST_TOKENS = 4500
# Sonnet 5.5 on OpenRouter: $2 per million input tokens, plus about $2.60 of replies per 1,000
# requests (also measured). Embedding a message costs well under a cent per 1,000 requests.
INPUT_DOLLARS_PER_TOKEN = 2e-6
REPLY_DOLLARS_PER_1000 = 2.60
SEEDS = (1, 2, 3, 4, 5)
CATEGORIES = ("direct", "paraphrase", "followup", "ambiguous", "dormant")


async def cached_embedder(texts):
    return embed(texts)


def records(world: World) -> List[AgentRecord]:
    return [AgentRecord(a.name, a.description, last_used_at=world.last_used[a.name].isoformat()) for a in world.agents]


def shipped(embedder=cached_embedder):
    """The code OpenPoke actually runs, not a copy of it."""

    def run(case: Case, world: World) -> List[str]:
        shown, _ = asyncio.run(select_agents(records(world), case.message, render_transcript(case), limit=LIMIT, embed=embedder))
        return [agent.name for agent in shown]

    return run


# name -> (strategy, shows everything it returns?)
STRATEGIES = {
    "Original: show everyone": (S.full_roster, True),
    "Archive after 30 days": (S.archive_30_days, True),
    "Group similar agents": (S.clustering, True),
    "Most recently used": (S.recency, False),
    "Word matching": (S.keyword, False),
    "Search by meaning": (S.semantic, False),
    "Meaning + conversation in one search": (S.semantic_with_context, False),
    "Combined, no meaning search": (shipped(None), False),
    "Combined (shipped)": (shipped(), False),
    "  ...without word matching": (S.combined_from("meaning", "conversation"), False),
    "  ...without meaning": (S.combined_from("words", "conversation"), False),
    "  ...without conversation": (S.combined_from("words", "meaning"), False),
    "  ...plus recent use": (S.combined_from("words", "meaning", "conversation", "recent use"), False),
}


def evaluate(split: str, size: int) -> Dict[str, dict]:
    cases = [c for c in build_cases() if c.split == split and c.expected]
    worlds = {(c.id, s): build_world(c, size, s) for c in cases for s in SEEDS}
    results = {}
    for label, (strategy, unlimited) in STRATEGIES.items():
        hits: Dict[str, List[bool]] = {c: [] for c in CATEGORIES}
        shown_counts, prompt_tokens, positions = [], [], []
        for case in cases:
            for seed in SEEDS:
                world = worlds[case.id, seed]
                shown = strategy(case, world)
                shown = shown if unlimited else shown[:LIMIT]
                hits[case.category].append(case.expected in shown)
                shown_counts.append(len(shown))
                if case.expected in shown:
                    positions.append(shown.index(case.expected) + 1)
                by_name = {a.name: a for a in world.agents}
                # Long lists get names only, like the original prompt; shortlists also show descriptions.
                listed = [AgentRecord(n, "" if unlimited else by_name[n].description) for n in shown]
                prompt_tokens.append(len(render_agents(listed)) / CHARS_PER_TOKEN)
        everything = [h for values in hits.values() for h in values]
        results[label] = {
            "found": statistics.mean(everything),
            **{c: statistics.mean(v) for c, v in hits.items()},
            "agents_shown": statistics.mean(shown_counts),
            "average_position": statistics.mean(positions),
            "list_tokens": statistics.mean(prompt_tokens),
            "request_tokens": statistics.mean(prompt_tokens) + REST_OF_REQUEST_TOKENS,
            "cost_per_1000": 1000 * INPUT_DOLLARS_PER_TOKEN * (statistics.mean(prompt_tokens) + REST_OF_REQUEST_TOKENS) + REPLY_DOLLARS_PER_1000,
            "list_share_of_request": statistics.mean(prompt_tokens) / (statistics.mean(prompt_tokens) + REST_OF_REQUEST_TOKENS),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--size", type=int, default=500)
    args = parser.parse_args()
    results = evaluate(args.split, args.size)
    print(f"{args.split} set, {args.size} agents, {len(SEEDS)} random rosters\n")
    print(f"{'':38s}{'found':>7}" + "".join(f"{c:>12}" for c in CATEGORIES))
    for label, r in results.items():
        print(f"{label:38s}{r['found']:7.0%}" + "".join(f"{r[c]:12.0%}" for c in CATEGORIES))
    print(f"\n{'':38s}{'shown':>7}{'position':>10}{'list tokens':>13}{'request tokens':>16}{'list share':>12}{'$/1000':>9}")
    for label, r in results.items():
        print(f"{label:38s}{r['agents_shown']:7.0f}{r['average_position']:10.1f}{r['list_tokens']:13,.0f}{r['request_tokens']:16,.0f}{r['list_share_of_request']:12.0%}{r['cost_per_1000']:9.2f}")
    out = Path(__file__).parent / "results" / f"retrieval_{args.split}_{args.size}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
