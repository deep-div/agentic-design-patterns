import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import aiosqlite
from agent_framework import Message
from agent_framework.orchestrations import HandoffBuilder

from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

from ._handoff import apply_handoffs
from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent
from .web_agent import web_agent

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file, so this
# module keeps its own table (other frameworks store a different shape of
# history) and prefixes the key so the same raw conversation_id used against
# another framework/pattern can't collide here.
_THREAD_PREFIX = "agent_framework:swarm:"

_INIT_SQL = (
    "CREATE TABLE IF NOT EXISTS agent_framework_swarm_conversations ("
    "conversation_id TEXT PRIMARY KEY, messages TEXT NOT NULL)"
)

AGENTS = [web_agent, flight_agent, restaurant_agent, commerce_agent, content_agent, news_agent]
AGENTS_BY_NAME = {agent.name: agent for agent in AGENTS}

# HandoffBuilder wires handoff_to_* tools between agents based on the topology,
# while as_agent() exposes the same .run(history, stream=...) interface as a regular Agent.
# with_autonomous_mode() prevents human-in-the-loop checkpoints,
# allowing each query to complete in a single run, including handoffs.
# _build_swarm() creates a fresh workflow per request to prevent state leakage,
# as reusing a module-level instance can leave stale pending requests across conversations.
def _build_swarm(start_agent_name: str | None = None) -> Any:
    start_agent = AGENTS_BY_NAME.get(start_agent_name, web_agent) if start_agent_name else web_agent
    builder = (
        HandoffBuilder(participants=AGENTS)
        .with_start_agent(start_agent)
        .with_autonomous_mode(turn_limits={agent.name: 1 for agent in AGENTS})
    )
    builder = apply_handoffs(builder, AGENTS_BY_NAME)
    return builder.build().as_agent(name="swarm")


def _last_active_agent(messages: list[Message]) -> str | None:
    """Resume on whichever agent produced the most recent assistant message,
    instead of always re-entering at web_agent — otherwise every turn pays an
    extra handoff hop to get back to the specialist that was already handling
    the conversation."""
    for message in reversed(messages):
        if message.role == "assistant" and message.author_name:
            return message.author_name
    return None


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


# WorkflowAgent.REQUEST_INFO_FUNCTION_NAME identifies synthetic function calls
# created when a workflow pauses at a request_info checkpoint.
# Since we rebuild workflows and replay history instead of resuming checkpoints,
# these calls never receive their matching function_result.
# Persisting them causes the model provider to reject the next request,
# so remove any message containing them before storage or model replay.
_REQUEST_INFO_FUNCTION_NAME = "request_info"


def _drop_pending_requests(messages: list[Message]) -> list[Message]:
    return [
        message
        for message in messages
        if not any(
            getattr(content, "type", None) == "function_call"
            and getattr(content, "name", None) == _REQUEST_INFO_FUNCTION_NAME
            for content in message.contents
        )
    ]


async def _load_messages(conversation_id: str) -> list[Message]:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        cursor = await db.execute(
            "SELECT messages FROM agent_framework_swarm_conversations WHERE conversation_id = ?",
            (_thread_id(conversation_id),),
        )
        row = await cursor.fetchone()
    if row is None:
        return []
    messages = [Message.from_dict(entry) for entry in json.loads(row[0])]
    return _drop_pending_requests(messages)


async def _save_messages(conversation_id: str, messages: list[Message]) -> None:
    payload = json.dumps([m.to_dict() for m in messages])
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        await db.execute(
            "INSERT INTO agent_framework_swarm_conversations (conversation_id, messages) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET messages = excluded.messages",
            (_thread_id(conversation_id), payload),
        )
        await db.commit()


async def run(query: str, conversation_id: str) -> str:
    history = await _load_messages(conversation_id)
    start_agent_name = _last_active_agent(history)
    history.append(Message("user", [query]))
    response = await _build_swarm(start_agent_name).run(history)
    await _save_messages(conversation_id, _drop_pending_requests([*history, *response.messages]))
    return response.text


def _iter_text_and_reasoning(update: Any) -> Iterator[tuple[str, str]]:
    """Normalize a streamed update's contents into ('text'|'reasoning', delta)
    pairs. Agent Framework streams a flat list of Content items per update;
    text deltas carry type 'text', model reasoning carries type
    'text_reasoning'. Each segment ends with a '.done' event that re-emits
    the FULL accumulated text as one merge_mode='replace' content — skip
    those, since every piece was already streamed via the preceding
    merge_mode='append' deltas; otherwise the whole segment gets yielded a
    second time as one big chunk right after being streamed incrementally."""
    for content in getattr(update, "contents", None) or []:
        if getattr(content, "merge_mode", None) == "replace":
            continue
        content_type = getattr(content, "type", None)
        text = getattr(content, "text", None)
        if not text:
            continue
        if content_type == "text":
            yield ("text", text)
        elif content_type == "text_reasoning":
            yield ("reasoning", text)


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the active peer's reasoning headlines and answer text, markers
    already resolved to real links, then a final event with the fully
    collected answer."""
    reset_citations()
    history = await _load_messages(conversation_id)
    start_agent_name = _last_active_agent(history)
    history.append(Message("user", [query]))
    buffer = CitationStreamBuffer()
    answer_parts: list[str] = []

    response_stream = _build_swarm(start_agent_name).run(history, stream=True)
    async for update in response_stream:
        for kind, delta in _iter_text_and_reasoning(update):
            if kind == "reasoning":
                yield {"type": "reasoning", "value": delta}
                continue
            text = buffer.feed(delta)
            if text:
                answer_parts.append(text)
                yield {"type": "text", "value": text}

    text = buffer.flush()
    if text:
        answer_parts.append(text)
        yield {"type": "text", "value": text}

    final = await response_stream.get_final_response()
    await _save_messages(conversation_id, _drop_pending_requests([*history, *final.messages]))

    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
