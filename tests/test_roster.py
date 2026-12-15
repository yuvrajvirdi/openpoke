import json
import os
import threading

import pytest

from server.services.execution.roster import AgentRoster


def test_same_agent_is_reused_despite_case_spacing_or_punctuation(roster):
    first, created = roster.assign("Email to Alice", "Ask Alice about lunch")
    assert created
    for spelling in ("email to alice", "Email  to Alice ", "Email to Alice!", "Email-to-Alice"):
        record, created = roster.assign(spelling, "Follow up")
        assert (record.name, created) == (first.name, False)
    assert roster.get_agents() == ["Email to Alice"]


@pytest.mark.parametrize("one, other", [("C++ Project", "C# Project"), ("Email to Alice Chen", "Email to Alice Wong"), ("Order 12", "Order 21")])
def test_different_agents_are_never_merged(roster, one, other):
    roster.assign(one)
    assert roster.assign(other)[1]
    assert len(roster.get_agents()) == 2


def test_first_job_becomes_the_description_and_survives_restart(roster):
    roster.assign("Tokyo Trip", "Find  restaurants\nin Tokyo")
    roster.assign("Tokyo Trip", "Now book one")
    reloaded = AgentRoster(roster._roster_path).get_records()[0]
    assert reloaded.description == "Find restaurants in Tokyo"
    assert reloaded.last_used_at


def test_long_descriptions_are_shortened(roster):
    assert len(roster.assign("Long", "word " * 200)[0].description) <= 160


def test_old_roster_format_still_loads(tmp_path):
    path = tmp_path / "roster.json"
    path.write_text(json.dumps(["Email to Alice", "Vercel Job Offer"]))
    roster = AgentRoster(path)
    assert roster.get_agents() == ["Email to Alice", "Vercel Job Offer"]
    # The next job fills in the missing description.
    assert roster.assign("Email to Alice", "Ask about lunch")[0].description == "Ask about lunch"


def test_failed_save_does_not_wipe_the_roster(roster, monkeypatch):
    roster.assign("Email to Alice")

    def broken_replace(*_):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken_replace)
    roster.assign("Email to Bob")
    monkeypatch.undo()
    assert AgentRoster(roster._roster_path).get_agents() == ["Email to Alice"]


def test_unreadable_roster_is_kept_for_recovery(tmp_path):
    path = tmp_path / "roster.json"
    path.write_text('[{"name": "Email to Al')
    roster = AgentRoster(path)
    roster.assign("Email to Bob")
    assert (tmp_path / "roster.corrupt.json").read_text().startswith('[{"name": "Email to Al')


def test_simultaneous_additions_are_all_kept(tmp_path):
    path = tmp_path / "roster.json"
    rosters = [AgentRoster(path) for _ in range(4)]
    threads = [threading.Thread(target=rosters[i % 4].assign, args=(f"Agent {i}",)) for i in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(AgentRoster(path).get_agents()) == 40
