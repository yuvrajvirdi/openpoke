import asyncio
import json

from server.agents.interaction_agent.agent import prepare_message_with_history
from server.agents.interaction_agent.tools import handle_tool_call


async def prompt(message, transcript=""):
    return (await prepare_message_with_history(message, transcript))[0]["content"]


async def test_prompt_stays_small_as_the_roster_grows(fill):
    fill(50)
    small = len(await prompt("any news on order 7?"))
    fill(1000)
    large = len(await prompt("any news on order 7?"))
    assert large < small * 1.1


async def test_prompt_shows_descriptions_and_says_more_agents_exist(fill, roster):
    fill(100)
    roster.assign("Email to Alice", 'Ask "Alice" <about> lunch')
    content = await prompt("what did alice say?")
    assert content.count("<agent name=") == 12
    assert 'description="Ask &quot;Alice&quot; &lt;about&gt; lunch"' in content
    assert "12 most relevant of 101 agents" in content


async def test_empty_roster_still_says_none(roster):
    assert "<active_agents>\nNone\n</active_agents>" in await prompt("hi")


async def test_find_agents_reaches_agents_that_were_not_shown(fill, roster):
    fill(100)
    roster.assign("Email to Alice", "Ask Alice about lunch")
    assert "Email to Alice" not in await prompt("any news on order 7?")
    result = await handle_tool_call("find_agents", {"query": "alice lunch"})
    assert result.payload["agents"][0]["name"] == "Email to Alice"
    assert result.payload["total_agents"] == 101


async def test_other_spelling_runs_the_original_agent(roster, dispatched):
    await handle_tool_call("send_message_to_agent", {"agent_name": "Email to Alice", "instructions": "Ask about lunch"})
    result = await handle_tool_call("send_message_to_agent", json.dumps({"agent_name": "email to alice!", "instructions": "Any reply?"}))
    await asyncio.sleep(0)
    assert result.payload["new_agent_created"] is False
    assert dispatched == ["Email to Alice", "Email to Alice"]


async def test_bad_tool_arguments_return_an_error_instead_of_raising(roster):
    assert not (await handle_tool_call("find_agents", {})).success
    assert not (await handle_tool_call("find_agents", "{not json")).success
