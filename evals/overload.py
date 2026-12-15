"""Agent overload report: what happens to the same requests as the roster grows?

    python -m evals.overload

Reads saved results from run_routing, so it is free to run. Overload is measured two ways:

  load    irrelevant agents shown, and input tokens the model reads, per request
  harm    routing mistakes: the wrong agent was used, or a duplicate was created

A fixed OpenPoke should keep both flat from 30 agents to 1,000. Requests where the model used no
agent (it usually asked a question instead) are listed separately, because nothing was misrouted.
"""

from __future__ import annotations

import json
import statistics
from math import comb
from pathlib import Path
from typing import Any, Dict, List

from .run_retrieval import LIMIT

RESULTS = Path(__file__).parent / "results"
MISROUTED = ("wrong agent", "duplicate created")


def measure(rows: List[Dict[str, Any]], size: int) -> Dict[str, Any]:
    shown = size if rows[0]["version"] == "original" else min(size, LIMIT)
    return {
        "agents": size,
        "version": rows[0]["version"],
        "requests": len(rows),
        "irrelevant_agents_shown": shown - 1,
        "input_tokens": round(statistics.mean(r["input_tokens"] for r in rows)),
        "cost_per_1000": round(1000 * statistics.mean(r["cost"] for r in rows), 2),
        "wrong_agent": sum(r["outcome"] == "wrong agent" for r in rows),
        "duplicates": sum(r["outcome"] == "duplicate created" for r in rows),
        "no_agent_used": sum(r["outcome"] == "no agent used" for r in rows),
        "correct": sum(r["correct"] for r in rows),
    }


def sign_test(rows: List[Dict[str, Any]]) -> str:
    """Exact paired test: could the difference in misrouted requests just be luck?"""

    by_version = {v: {r["id"]: r["outcome"] in MISROUTED for r in rows if r["version"] == v} for v in ("original", "new")}
    shared = by_version["original"].keys() & by_version["new"].keys()
    fixed = sum(by_version["original"][i] and not by_version["new"][i] for i in shared)
    broke = sum(by_version["new"][i] and not by_version["original"][i] for i in shared)
    n = fixed + broke
    p = min(1.0, 2 * sum(comb(n, k) for k in range(max(fixed, broke), n + 1)) / 2**n) if n else 1.0
    return f"misroutes fixed {fixed}, introduced {broke}, p={p:.3f}"


def main() -> None:
    files = sorted(RESULTS.glob("overload_haiku_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1])) + [RESULTS / "routing_test_500.json"]
    report = []
    for path in files:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{data['model']}, {data['agents']} agents")
        print(f"  {'':10s}{'irrelevant':>11}{'tokens':>8}{'$/1000':>8}{'correct':>9}{'wrong':>7}{'duplicate':>11}{'no agent':>10}")
        for version in ("original", "new"):
            rows = [r for r in data["rows"] if r["version"] == version]
            if not rows:
                continue
            m = measure(rows, data["agents"])
            report.append({"model": data["model"], **m})
            print(f"  {version:10s}{m['irrelevant_agents_shown']:11d}{m['input_tokens']:8d}{m['cost_per_1000']:8.2f}"
                  f"{m['correct']:6d}/{m['requests']}{m['wrong_agent']:7d}{m['duplicates']:11d}{m['no_agent_used']:10d}")
        print("  " + sign_test(data["rows"]))
    (RESULTS / "overload_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
