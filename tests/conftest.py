import json

import pytest

from server.agents.interaction_agent import agent as interaction_agent
from server.agents.interaction_agent import tools
from server.services.execution.log_store import ExecutionAgentLogStore
from server.services.execution.roster import AgentRoster


@pytest.fixture
def roster(tmp_path, monkeypatch):
    """A throwaway roster wired into the interaction agent. No network, no real data."""

    roster = AgentRoster(tmp_path / "roster.json")
    for module in (interaction_agent, tools):
        monkeypatch.setattr(module, "get_agent_roster", lambda: roster)
        monkeypatch.setattr(module, "get_embedder", lambda: None)
    logs = ExecutionAgentLogStore(tmp_path / "logs")
    monkeypatch.setattr(tools, "get_execution_agent_logs", lambda: logs)
    return roster


@pytest.fixture
def dispatched(monkeypatch):
    """Record which agents would run, without running them."""

    calls = []

    class FakeBatchManager:
        async def execute_agent(self, agent_name, instructions):
            calls.append(agent_name)
            return type("Result", (), {"success": True})()

    monkeypatch.setattr(tools, "_EXECUTION_BATCH_MANAGER", FakeBatchManager())
    return calls


@pytest.fixture
def fill(roster):
    def _fill(count):
        entries = [
            {"name": f"Order {i} Tracking", "description": f"Track the shipping status of order {i}.", "last_used_at": f"2026-01-01T00:{i // 60:02d}:{i % 60:02d}"}
            for i in range(count)
        ]
        roster._roster_path.write_text(json.dumps(entries))
        roster.load()

    return _fill
