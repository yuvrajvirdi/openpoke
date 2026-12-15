"""How long does each approach take? Choosing the agents, then the model's reply.

    python -m evals.run_timing                 time choosing (embedding requests are live, under a cent)
    python -m evals.run_timing --replies 10    also time real model replies (about $0.45)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from server.config import get_settings
from server.openrouter_client import request_embeddings

from .dataset import build_cases, build_world
from .run_retrieval import LIMIT, STRATEGIES, records
from .run_routing import ask_model, build_request

USES_MEANING = {"Group similar agents", "Search by meaning", "Meaning + conversation in one search", "Combined (shipped)"}
APPROACHES = [name for name in STRATEGIES if not name.startswith("  ...")]


async def embedding_seconds(messages: List[str]) -> List[float]:
    """Live time to embed one message, which every meaning-based approach waits for."""

    times = []
    for message in messages:
        began = time.perf_counter()
        await request_embeddings(model=get_settings().embedding_model, texts=[message], dimensions=256)
        times.append(time.perf_counter() - began)
    return times


def choosing_seconds(cases, size: int) -> Dict[str, float]:
    """Median time to rank the roster on this machine, with saved embeddings."""

    out = {}
    for name in APPROACHES:
        strategy = STRATEGIES[name][0]
        strategy(cases[0], build_world(cases[0], size, 1))  # warm up; also builds the groups once for clustering
        times = []
        for case in cases:
            world = build_world(case, size, 1)
            began = time.perf_counter()
            strategy(case, world)
            times.append(time.perf_counter() - began)
        out[name] = statistics.median(times)
    return out


async def reply_seconds(cases, size: int) -> Dict[str, List[float]]:
    """Time the model's first reply, one request at a time, alternating which version goes first."""

    out: Dict[str, List[float]] = {"original": [], "new": []}
    for index, case in enumerate(cases):
        agents = records(build_world(case, size, 1))
        for version in ("original", "new") if index % 2 == 0 else ("new", "original"):
            system, content, tools = await build_request(version, case, agents)
            # Time only the request itself, not the pause that keeps us under the rate limit.
            timing: Dict[str, Any] = {}
            await ask_model(messages=[{"role": "user", "content": content}], system=system, tools=tools, timing=timing)
            out[version].append(timing["seconds"])
    return out


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--replies", type=int, default=0)
    args = parser.parse_args()
    cases = [c for c in build_cases() if c.split == "test" and c.expected]
    sample = random.Random(0).sample(cases, 20)

    network = await embedding_seconds([c.message for c in sample])
    choosing = await asyncio.to_thread(choosing_seconds, cases, args.size)
    report: Dict[str, Any] = {"agents": args.size, "shown_limit": LIMIT, "embedding_request_seconds": {"median": statistics.median(network), "slowest": max(network)}, "choosing": {}}
    print(f"{args.size} agents. One embedding request: median {statistics.median(network):.3f}s, slowest {max(network):.3f}s\n")
    for name in APPROACHES:
        total = choosing[name] + (statistics.median(network) if name in USES_MEANING else 0.0)
        report["choosing"][name] = {"ranking_seconds": choosing[name], "total_seconds": total}
        print(f"{name:38s} ranking {choosing[name] * 1000:7.1f} ms   total {total * 1000:7.1f} ms")
    if args.replies:
        replies = await reply_seconds(sample[: args.replies], args.size)
        report["model"], report["reply_seconds"] = get_settings().interaction_agent_model, replies
        for version, times in replies.items():
            print(f"{version} model reply: median {statistics.median(times):.2f}s, mean {statistics.mean(times):.2f}s, range {min(times):.2f}-{max(times):.2f}s")
        gaps = [o - n for o, n in zip(replies["original"], replies["new"])]
        print(f"original minus new, per request: median {statistics.median(gaps):.2f}s; new was faster in {sum(g > 0 for g in gaps)}/{len(gaps)}")
    (Path(__file__).parent / "results" / f"timing_{args.size}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
