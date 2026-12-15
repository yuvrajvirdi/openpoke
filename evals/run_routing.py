"""Step 2: does the real model pick the right agent? Uses OpenRouter and costs money.

    python -m evals.run_routing --budget 3

Each version of OpenPoke gets the same requests, its own real system prompt and its own tools.
No email is sent and no agent runs: the script stops once the model has chosen an agent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from server.agents.interaction_agent import agent as interaction
from server.agents.interaction_agent.tools import get_tool_schemas
from server.config import get_settings
from server.openrouter_client import OpenRouterError, request_chat_completion
from server.services.execution.roster import AgentRecord, agent_key
from server.services.execution.selection import select_agents

from .dataset import Case, World, build_cases, build_world, render_transcript
from .run_retrieval import LIMIT, cached_embedder, records

HERE = Path(__file__).parent
ORIGINAL_PROMPT = (HERE / "baseline" / "system_prompt.md").read_text(encoding="utf-8").strip()
MAX_STEPS = 5
VERSIONS = ("original", "new", "new_without_meaning")


class Budget:
    def __init__(self, limit: float):
        self.limit, self.spent = limit, 0.0


async def build_request(version: str, case: Case, agents: List[AgentRecord]):
    """Return (system prompt, user message, tools) exactly as that version would send them."""

    transcript = render_transcript(case)
    if version == "original":
        system = ORIGINAL_PROMPT
        tools = [t for t in get_tool_schemas() if t["function"]["name"] != "find_agents"]
        listed = interaction.render_agents([AgentRecord(a.name) for a in agents])
    else:
        system, tools = interaction.build_system_prompt(), get_tool_schemas()
        embed = cached_embedder if version == "new" else None
        shown, total = await select_agents(agents, case.message, transcript, limit=LIMIT, embed=embed)
        listed = interaction.render_agents(shown)
        listed += f"\n<note>Showing the {len(shown)} most relevant of {total} agents. Use find_agents to search the rest.</note>"
    content = "\n\n".join(
        [
            interaction._render_conversation_history(transcript),
            f"<active_agents>\n{listed}\n</active_agents>",
            interaction._render_current_turn(case.message, "user"),
        ]
    )
    return system, content, tools


async def live_embedder(texts):
    from server.services.execution import get_embedding_cache

    # Agents are already in the benchmark cache; only the model's own search text needs a request.
    vector = (await get_embedding_cache()._request([texts[0]]))[0]
    return [vector, *(await cached_embedder(texts[1:]))]


_next_start = 0.0


async def ask_model(timing: Optional[Dict[str, float]] = None, **request: Any) -> Dict[str, Any]:
    """Stay under 20 requests a minute (the new-account limit) and wait when OpenRouter asks us to."""

    global _next_start
    for attempt in range(6):
        now = time.monotonic()
        _next_start = max(now, _next_start + 3.6)
        await asyncio.sleep(_next_start - now)
        try:
            began = time.perf_counter()
            response = await request_chat_completion(model=get_settings().interaction_agent_model, **request)
            if timing is not None:
                timing["seconds"] = time.perf_counter() - began
            return response
        except OpenRouterError as exc:
            if not any(text in str(exc) for text in ("in_flight_budget", "(429)")) or attempt == 5:
                raise
            await asyncio.sleep(20 * (attempt + 1))
    raise AssertionError("unreachable")


async def run_case(version: str, case: Case, world: World, budget: Budget, gate: asyncio.Semaphore) -> Dict[str, Any]:
    agents = records(world)
    names = {a.name for a in agents}
    by_key = {agent_key(a.name): a.name for a in agents}
    system, content, tools = await build_request(version, case, agents)
    messages: List[Dict[str, Any]] = [{"role": "user", "content": content}]
    row: Dict[str, Any] = {"id": case.id, "category": case.category, "message": case.message, "expected": case.expected,
                           "version": version, "chosen": [], "created": [], "searches": [], "steps": 0, "input_tokens": 0, "cost": 0.0}
    async with gate:
        for _ in range(MAX_STEPS):
            if budget.spent >= budget.limit:
                raise RuntimeError(f"Budget of ${budget.limit} reached")
            response = await ask_model(messages=messages, system=system, tools=tools)
            usage = response.get("usage") or {}
            row["steps"] += 1
            row["input_tokens"] += usage.get("prompt_tokens", 0)
            row["cost"] += usage.get("cost") or 0.0
            budget.spent += usage.get("cost") or 0.0
            reply = response["choices"][0]["message"]
            calls = reply.get("tool_calls") or []
            messages.append({"role": "assistant", "content": reply.get("content") or "", **({"tool_calls": calls} if calls else {})})
            stop = not calls
            for call in calls:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"] or "{}")
                result: Any = {"status": "delivered"}
                if name == "send_message_to_agent":
                    stop = True
                    requested = args.get("agent_name", "")
                    # The original reuses an agent only on an exact name; the new roster also accepts other spellings.
                    actual = requested if version == "original" or requested in names else by_key.get(agent_key(requested), requested)
                    row["chosen"].append(actual)
                    if actual not in names:
                        row["created"].append(actual)
                elif name == "find_agents":
                    found, total = await select_agents(agents, args.get("query", ""), limit=LIMIT, embed=live_embedder if version == "new" else None)
                    row["searches"].append(args.get("query", ""))
                    result = {"agents": [{"name": a.name, "description": a.description} for a in found], "total_agents": total}
                elif name in ("wait", "send_draft"):
                    stop = True
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"tool": name, "status": "success", "result": result})})
            if stop:
                break
    if case.expected:
        row["correct"] = case.expected in row["chosen"]
        row["outcome"] = "right agent" if row["correct"] else "duplicate created" if row["created"] else "wrong agent" if row["chosen"] else "no agent used"
    else:
        row["correct"] = bool(row["created"]) and len(row["created"]) == len(row["chosen"])
        row["outcome"] = "new agent" if row["correct"] else "wrong agent" if row["chosen"] else "no agent used"
    return row


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    existing = [r for r in rows if r["expected"]]
    new = [r for r in rows if not r["expected"]]
    return {
        "requests": len(rows),
        "right_agent_used": statistics.mean(r["correct"] for r in existing) if existing else None,
        "by_category": {c: f"{sum(r['correct'] for r in rows if r['category'] == c)}/{sum(r['category'] == c for r in rows)}" for c in dict.fromkeys(r["category"] for r in rows)},
        "mistakes": dict(Counter(r["outcome"] for r in existing if not r["correct"])),
        "new_task_handled": f"{sum(r['correct'] for r in new)}/{len(new)}",
        "requests_that_searched": sum(bool(r["searches"]) for r in rows),
        "input_tokens_per_request": round(statistics.mean(r["input_tokens"] for r in rows)),
        "cost_per_1000_requests": round(1000 * statistics.mean(r["cost"] for r in rows), 2),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--budget", type=float, default=3.0, help="stop once this many dollars are spent")
    parser.add_argument("--parallel", type=int, default=2, help="requests in progress at once")
    parser.add_argument("--limit", type=int, default=0, help="only run N random requests (for a trial)")
    parser.add_argument("--categories", nargs="+", help="only run these kinds of request")
    parser.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS)
    parser.add_argument("--name", help="name of the results file; rerun with the same name to resume")
    args = parser.parse_args()

    cases = [c for c in build_cases() if c.split == args.split and (not args.categories or c.category in args.categories)]
    if args.limit:
        cases = random.Random(0).sample(cases, min(args.limit, len(cases)))
    out = HERE / "results" / f"{args.name or f'routing_{args.split}_{args.size}'}.json"
    out.parent.mkdir(exist_ok=True)
    rows: List[Dict[str, Any]] = json.loads(out.read_text(encoding="utf-8"))["rows"] if out.exists() else []
    finished = {(r["version"], r["id"]) for r in rows}
    budget, gate = Budget(args.budget), asyncio.Semaphore(args.parallel)

    def save() -> None:
        versions = [v for v in VERSIONS if any(r["version"] == v for r in rows)]
        report = {"model": get_settings().interaction_agent_model, "agents": args.size, "split": args.split,
                  "summary": {v: summarize([r for r in rows if r["version"] == v]) for v in versions}, "rows": rows}
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    async def run_and_save(version: str, case: Case) -> None:
        rows.append(await run_case(version, case, build_world(case, args.size), budget, gate))
        save()

    todo = [(v, c) for c in cases for v in args.versions if (v, c.id) not in finished]
    outcomes = await asyncio.gather(*(run_and_save(v, c) for v, c in todo), return_exceptions=True)
    errors = [str(o) for o in outcomes if isinstance(o, BaseException)]
    for version, summary in json.loads(out.read_text(encoding="utf-8"))["summary"].items():
        print(version, json.dumps(summary, indent=2))
    for r in rows:
        if not r["correct"]:
            print(f"   miss {r['version']} [{r['category']}] {r['message']!r} expected={r['expected']!r} chosen={r['chosen']} ({r['outcome']})")
    print(f"spent ${budget.spent:.3f}; {len(errors)} requests not finished {errors[:2]}")


if __name__ == "__main__":
    asyncio.run(main())
