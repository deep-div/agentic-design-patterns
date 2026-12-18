import asyncio
import functools
import json
import operator
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite
from autogen_agentchat.conditions import MaxMessageTermination, TextMessageTermination
from autogen_agentchat.messages import ModelClientStreamingChunkEvent, ThoughtEvent
from autogen_agentchat.teams import Swarm

from packages.core.logger import logger
from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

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
# module keeps its own table and prefixes the key so the same raw
# conversation_id used against another framework/pattern can't collide here.
_THREAD_PREFIX = "autogen:swarm:"

_conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=5)
_conn.execute(
    "CREATE TABLE IF NOT EXISTS autogen_swarm_conversations "
    "(thread_id TEXT PRIMARY KEY, state TEXT NOT NULL)"
)
_conn.commit()

AGENTS = [
    web_agent,
    flight_agent,
    restaurant_agent,
    commerce_agent,
    content_agent,
    news_agent,
]

# Swarm picks the next speaker purely off HandoffMessage — a plain
# TextMessage from one of our agents means the active peer gave a final
# answer with no further handoff, so that's the natural end of a turn.
# Scoped to agent names only: an unscoped TextMessageTermination() also
# matches the user's own task message, which terminates the run before any
# agent gets to act. MaxMessageTermination is just a safety cap against an
# agent/handoff loop.
termination = functools.reduce(
    operator.or_, (TextMessageTermination(source=agent.name) for agent in AGENTS)
) | MaxMessageTermination(20)

# The team itself is a module-level singleton (like the supervisor), so its
# shared state is reset/restored per conversation_id on every run. Two
# conversations resetting/restoring/running it concurrently would interleave
# on the same in-memory team (the "running"/"already started" races, or
# tool_call/tool_response pairs from different turns getting mixed into the
# same model_context) — this lock makes runs against the shared team
# strictly serial, one conversation's full restore->run->save at a time.
team = Swarm(AGENTS, termination_condition=termination)
_team_lock = asyncio.Lock()


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


async def _load_state(conversation_id: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as conn:
        async with conn.execute(
            "SELECT state FROM autogen_swarm_conversations WHERE thread_id = ?",
            (_thread_id(conversation_id),),
        ) as cursor:
            row = await cursor.fetchone()
    return json.loads(row[0]) if row else None


async def _save_state(conversation_id: str, state: dict) -> None:
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "INSERT INTO autogen_swarm_conversations (thread_id, state) VALUES (?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET state = excluded.state",
            (_thread_id(conversation_id), json.dumps(state, default=str)),
        )
        await conn.commit()


async def _restore(conversation_id: str) -> None:
    """Reset the shared team to a clean slate, then load this conversation's
    prior turns if any exist — the team instance is a module-level
    singleton, so each run must start from the right history."""
    await _reset_team()
    state = await _load_state(conversation_id)
    if state is not None:
        await team.load_state(state)


async def _reset_team() -> None:
    """Reset the shared Swarm, recovering from a stuck "running" flag if the
    previous run never got the chance to clear it.

    BaseGroupChat.run_stream sets self._is_running = True before entering
    its own try/finally — if an earlier run raised during startup (e.g. the
    embedded runtime failed to initialize) or its stream was abandoned
    without being fully drained/closed (e.g. the client disconnected), that
    flag is left stuck True forever, since team is a singleton shared by
    every conversation. There is no public API to force-clear it, so this is
    a deliberate, narrowly-scoped recovery for that one known failure mode —
    not a general-purpose error suppression."""
    try:
        await team.reset()
    except RuntimeError as exc:
        if "must be stopped before it can be reset" not in str(exc):
            raise
        logger.warning(
            "Swarm team was stuck in a running state; forcing a reset recovery."
        )
        team._is_running = False
        await team.reset()


def run(query: str, conversation_id: str) -> str:
    return asyncio.run(_run_async(query, conversation_id))


async def _run_async(query: str, conversation_id: str) -> str:
    async with _team_lock:
        await _restore(conversation_id)
        result = await team.run(task=query)
        await _save_state(conversation_id, await team.save_state())
        return result.messages[-1].content


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the active peer's reasoning headlines and answer text, markers
    already resolved to real links, then a final event with the fully
    collected answer."""
    reset_citations()
    async with _team_lock:
        await _restore(conversation_id)
        buffer = CitationStreamBuffer()
        answer_parts: list[str] = []

        async for event in team.run_stream(task=query):
            if isinstance(event, ThoughtEvent):
                yield {"type": "reasoning", "value": event.content}
                continue
            if not isinstance(event, ModelClientStreamingChunkEvent):
                continue
            text = buffer.feed(event.content)
            if text:
                answer_parts.append(text)
                yield {"type": "text", "value": text}

        text = buffer.flush()
        if text:
            answer_parts.append(text)
            yield {"type": "text", "value": text}

        await _save_state(conversation_id, await team.save_state())

    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
