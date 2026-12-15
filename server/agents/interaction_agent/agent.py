"""Interaction agent helpers for prompt construction."""

from html import escape
from pathlib import Path
from typing import Dict, List, Sequence

from ...config import get_settings
from ...services.execution import AgentRecord, get_agent_roster, get_embedder, select_agents

_prompt_path = Path(__file__).parent / "system_prompt.md"
SYSTEM_PROMPT = _prompt_path.read_text(encoding="utf-8").strip()


# Load and return the pre-defined system prompt from markdown file
def build_system_prompt() -> str:
    """Return the static system prompt for the interaction agent."""
    return SYSTEM_PROMPT


# Build structured message with conversation history, active agents, and current turn
async def prepare_message_with_history(
    latest_text: str,
    transcript: str,
    message_type: str = "user",
) -> List[Dict[str, str]]:
    """Compose a message that bundles history, roster, and the latest turn."""
    sections: List[str] = []

    sections.append(_render_conversation_history(transcript))
    active_agents = await _render_active_agents(latest_text, transcript)
    sections.append(f"<active_agents>\n{active_agents}\n</active_agents>")
    sections.append(_render_current_turn(latest_text, message_type))

    content = "\n\n".join(sections)
    return [{"role": "user", "content": content}]


# Format conversation transcript into XML tags for LLM context
def _render_conversation_history(transcript: str) -> str:
    history = transcript.strip()
    if not history:
        history = "None"
    return f"<conversation_history>\n{history}\n</conversation_history>"


# Show the agents most relevant to this turn
async def _render_active_agents(latest_text: str, transcript: str) -> str:
    roster = get_agent_roster()
    roster.load()
    shown, total = await select_agents(
        roster.get_records(),
        latest_text,
        transcript,
        limit=get_settings().roster_prompt_limit,
        embed=get_embedder(),
    )

    if not shown:
        return "None"

    rendered = render_agents(shown)
    if total > len(shown):
        rendered += f"\n<note>Showing the {len(shown)} most relevant of {total} agents. Use find_agents to search the rest.</note>"
    return rendered


# Format agents as XML tags with their descriptions
def render_agents(agents: Sequence[AgentRecord]) -> str:
    rendered: List[str] = []
    for agent in agents:
        name = escape(agent.name or "agent", quote=True)
        description = f' description="{escape(agent.description, quote=True)}"' if agent.description else ""
        rendered.append(f'<agent name="{name}"{description} />')
    return "\n".join(rendered)


# Wrap the current message in appropriate XML tags based on sender type
def _render_current_turn(latest_text: str, message_type: str) -> str:
    tag = "new_agent_message" if message_type == "agent" else "new_user_message"
    body = latest_text.strip()
    return f"<{tag}>\n{body}\n</{tag}>"
