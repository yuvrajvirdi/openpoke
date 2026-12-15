import pytest

from server.services.execution.roster import AgentRecord
from server.services.execution.selection import recent_context, select_agents


def crowd(*extra, size=100):
    filler = [AgentRecord(f"Order {i} Tracking", f"Track order {i}.", last_used_at=f"2026-06-{i % 28 + 1:02d}") for i in range(size)]
    return filler + list(extra)


ALICE = AgentRecord("Email to Alice", "Ask Alice about lunch on Friday.", last_used_at="2026-01-01")
DENTIST = AgentRecord("Dentist Appointment", "Book a cleaning with Dr. Patel.", last_used_at="2026-01-01")


async def names(agents, message, transcript="", limit=12, embed=None):
    shown, _ = await select_agents(agents, message, transcript, limit=limit, embed=embed)
    return [agent.name for agent in shown]


async def test_list_never_exceeds_the_limit():
    shown, total = await select_agents(crowd(ALICE, size=1000), "order status", limit=12)
    assert len(shown) == 12 and total == 1001


async def test_small_rosters_are_shown_whole_without_calling_embeddings():
    async def fail(_):
        raise AssertionError("should not be called")

    assert await names([ALICE, DENTIST], "hi", embed=fail) == ["Email to Alice", "Dentist Appointment"]


async def test_named_agent_is_first_even_if_unused_for_months():
    assert (await names(crowd(ALICE), "what did alice say?"))[0] == "Email to Alice"


async def test_follow_up_is_understood_from_the_conversation():
    transcript = "<user_message>ask alice about lunch</user_message>\n<poke_reply>on it.</poke_reply>"
    assert "Email to Alice" in await names(crowd(ALICE), "did she reply?", transcript)


async def test_meaning_finds_an_agent_that_shares_no_words():
    async def embed(texts):
        return [[1.0, 0.0] if ("teeth" in t or "Dentist" in t) else [0.0, 1.0] for t in texts]

    assert "Dentist Appointment" in await names(crowd(DENTIST), "teeth", embed=embed)


async def test_search_still_works_when_embeddings_fail():
    async def broken(_):
        raise RuntimeError("offline")

    assert (await names(crowd(ALICE), "what did alice say?", embed=broken))[0] == "Email to Alice"


async def test_recently_used_agents_fill_empty_spots():
    newest = AgentRecord("Newest", last_used_at="2026-12-31")
    shown = await names(crowd(newest), "zzz")
    assert len(shown) == 12 and shown[0] == "Newest"


def test_context_skips_wait_entries_and_unescapes_text():
    transcript = "<user_message>Q&amp;A with Alice</user_message>\n<wait>Already answered Bob</wait>"
    assert recent_context(transcript) == "Q&A with Alice"


@pytest.mark.parametrize("message", ["", "   ", "???", "the of and"])
async def test_messages_without_useful_words_do_not_crash(message):
    assert len(await names(crowd(ALICE), message)) == 12
