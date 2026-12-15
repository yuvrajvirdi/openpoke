"""Agent roster management."""

import fcntl
import json
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from ...logging_config import logger

_MAX_DESCRIPTION_CHARS = 160


@dataclass
class AgentRecord:
    """An execution agent. `description` is the first task it was given."""

    name: str
    description: str = ""
    created_at: str = ""
    last_used_at: str = ""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _summarize(instructions: str) -> str:
    text = " ".join(instructions.split())
    if len(text) <= _MAX_DESCRIPTION_CHARS:
        return text
    return text[: _MAX_DESCRIPTION_CHARS - 1].rstrip() + "…"


def agent_key(name: str) -> str:
    """Normalize a name, keeping symbols like C++ and C#."""

    return " ".join(re.sub(r"[^\w+#&@]+", " ", name.casefold()).split())


class AgentRoster:
    """Roster persisted as JSON. Also reads the old list-of-names format."""

    def __init__(self, roster_path: Path):
        self._roster_path = roster_path
        self._agents: List[AgentRecord] = []
        self._lock = threading.RLock()
        self.load()

    def load(self) -> None:
        """Load agents from roster.json."""

        with self._lock:
            try:
                data = json.loads(self._roster_path.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    raise ValueError("expected a list")
                self._agents = [self._parse(entry) for entry in data]
            except FileNotFoundError:
                self._agents = []
            except Exception as exc:
                logger.warning(f"Failed to load roster.json: {exc}")
                self._set_aside_unreadable_file()

    @staticmethod
    def _parse(entry: object) -> AgentRecord:
        if isinstance(entry, dict):
            return AgentRecord(**{key: str(entry.get(key) or "") for key in AgentRecord.__dataclass_fields__})
        return AgentRecord(name=str(entry))

    def _set_aside_unreadable_file(self) -> None:
        """Move an unreadable roster to roster.corrupt.json."""

        try:
            os.replace(self._roster_path, self._roster_path.with_suffix(".corrupt.json"))
        except OSError as exc:
            logger.warning(f"Failed to set aside unreadable roster.json: {exc}")

    def save(self) -> None:
        """Write to a temp file, then replace roster.json."""

        with self._lock:
            temp_path = self._roster_path.with_suffix(".tmp")
            try:
                self._roster_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path.write_text(
                    json.dumps([asdict(agent) for agent in self._agents], indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(temp_path, self._roster_path)
            except Exception as exc:
                logger.warning(f"Failed to save roster.json: {exc}")

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        """Lock the roster across threads and processes."""

        with self._lock:
            self._roster_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._roster_path.with_suffix(".lock"), "w") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                yield

    def assign(self, name: str, instructions: str = "") -> Tuple[AgentRecord, bool]:
        """Get or create the agent for a name. Returns (agent, created)."""

        with self._exclusive():
            self.load()
            record = self._match(name)
            created = record is None
            now = _now()
            if record is None:
                record = AgentRecord(name=" ".join(name.split()), created_at=now)
                self._agents.append(record)
            if not record.description:
                record.description = _summarize(instructions)
            record.last_used_at = now
            self.save()
            return record, created

    def _match(self, name: str) -> Optional[AgentRecord]:
        """Exact match first, then a normalized match."""

        for agent in self._agents:
            if agent.name == name:
                return agent
        key = agent_key(name)
        return next((agent for agent in self._agents if key and agent_key(agent.name) == key), None)

    def add_agent(self, agent_name: str) -> None:
        """Add an agent to the roster if not already present."""

        self.assign(agent_name)

    def get_agents(self) -> List[str]:
        """Get list of all agent names."""

        with self._lock:
            return [agent.name for agent in self._agents]

    def get_records(self) -> List[AgentRecord]:
        """Get every agent with its description and usage times."""

        with self._lock:
            return list(self._agents)

    def clear(self) -> None:
        """Clear the agent roster."""

        with self._lock:
            self._agents = []
            try:
                self._roster_path.unlink(missing_ok=True)
                logger.info("Cleared agent roster")
            except Exception as exc:
                logger.warning(f"Failed to clear roster.json: {exc}")


_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
_ROSTER_PATH = _DATA_DIR / "execution_agents" / "roster.json"

_agent_roster = AgentRoster(_ROSTER_PATH)


def get_agent_roster() -> AgentRoster:
    """Get the singleton roster instance."""
    return _agent_roster
