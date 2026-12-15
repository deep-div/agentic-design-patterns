import json
import asyncio
from contextvars import ContextVar
from queue import Queue
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite
from crewai.events import crewai_event_bus
from crewai.events.types.llm_events import (
    LLMStreamChunkEvent,
    LLMThinkingChunkEvent,
)

from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

from .supervisor_agent import supervisor


_stream_sink: ContextVar[Queue[tuple[str, Any]] | None] = ContextVar(
    "crewai_supervisor_stream_sink",
    default=None,
)


def _publish_stream_event(event: Any, event_type: str) -> None:
    sink = _stream_sink.get()
    if sink is None:
        return
    if getattr(event, "agent_role", None) != supervisor.role:
        return
    chunk = getattr(event, "chunk", "")
    if chunk:
        sink.put((event_type, chunk))


@crewai_event_bus.on(LLMStreamChunkEvent)
def _on_llm_stream_chunk(_source: Any, event: LLMStreamChunkEvent) -> None:
    _publish_stream_event(event, "text")


@crewai_event_bus.on(LLMThinkingChunkEvent)
def _on_llm_thinking_chunk(_source: Any, event: LLMThinkingChunkEvent) -> None:
    _publish_stream_event(event, "reasoning")

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# Keep CrewAI conversations separate from the other framework/pattern
# implementations even though they share one SQLite database.
_THREAD_PREFIX = "crewai:supervisor:"
_INIT_SQL = (
    "CREATE TABLE IF NOT EXISTS crewai_supervisor_conversations ("
    "conversation_id TEXT PRIMARY KEY, messages TEXT NOT NULL)"
)


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


def _normalise_message(message: Any) -> dict[str, str] | None:
    """Keep only the message shape accepted by Agent.kickoff()."""
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    content = message.get("content")
    if not isinstance(role, str) or not isinstance(content, str):
        return None
    return {"role": role, "content": content}


def _load_messages_sync(conversation_id: str) -> list[dict[str, str]]:
    with sqlite3.connect(DB_PATH, timeout=5) as db:
        db.execute(_INIT_SQL)
        row = db.execute(
            "SELECT messages FROM crewai_supervisor_conversations "
            "WHERE conversation_id = ?",
            (_thread_id(conversation_id),),
        ).fetchone()
    if row is None:
        return []
    return [
        message
        for raw_message in json.loads(row[0])
        if (message := _normalise_message(raw_message)) is not None
    ]


async def _load_messages(conversation_id: str) -> list[dict[str, str]]:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        async with db.execute(
            "SELECT messages FROM crewai_supervisor_conversations "
            "WHERE conversation_id = ?",
            (_thread_id(conversation_id),),
        ) as cursor:
            row = await cursor.fetchone()
    if row is None:
        return []
    return [
        message
        for raw_message in json.loads(row[0])
        if (message := _normalise_message(raw_message)) is not None
    ]


def _save_messages_sync(conversation_id: str, messages: list[dict[str, str]]) -> None:
    payload = json.dumps(messages)
    with sqlite3.connect(DB_PATH, timeout=5) as db:
        db.execute(_INIT_SQL)
        db.execute(
            "INSERT INTO crewai_supervisor_conversations "
            "(conversation_id, messages) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET messages = excluded.messages",
            (_thread_id(conversation_id), payload),
        )
        db.commit()


async def _save_messages(conversation_id: str, messages: list[dict[str, str]]) -> None:
    payload = json.dumps(messages)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(_INIT_SQL)
        await db.execute(
            "INSERT INTO crewai_supervisor_conversations "
            "(conversation_id, messages) VALUES (?, ?) "
            "ON CONFLICT(conversation_id) DO UPDATE SET messages = excluded.messages",
            (_thread_id(conversation_id), payload),
        )
        await db.commit()


def _append_turn(
    history: list[dict[str, str]], query: str, answer: str
) -> list[dict[str, str]]:
    return [*history, {"role": "user", "content": query}, {"role": "assistant", "content": answer}]


def run(query: str, conversation_id: str) -> str:
    """Run the CrewAI supervisor and persist the conversation."""
    reset_citations()
    history = _load_messages_sync(conversation_id)
    messages = [*history, {"role": "user", "content": query}]
    result = supervisor.kickoff(messages)
    answer = result.raw or ""
    _save_messages_sync(conversation_id, _append_turn(history, query, answer))
    return answer


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Run the supervisor and forward CrewAI's actual stream events."""
    reset_citations()
    history = await _load_messages(conversation_id)
    messages = [*history, {"role": "user", "content": query}]
    sink: Queue[tuple[str, Any]] = Queue()

    def run_supervisor() -> None:
        token = _stream_sink.set(sink)
        try:
            result = supervisor.kickoff(messages)
            sink.put(("done", result))
        except Exception as error:
            sink.put(("error", error))
        finally:
            _stream_sink.reset(token)

    supervisor_task = asyncio.create_task(asyncio.to_thread(run_supervisor))

    buffer = CitationStreamBuffer()
    answer_parts: list[str] = []
    result = None
    try:
        while True:
            event_type, value = await asyncio.to_thread(sink.get)
            if event_type == "text":
                text = buffer.feed(value)
                if text:
                    answer_parts.append(text)
                    yield {"type": "text", "value": text}
            elif event_type == "reasoning":
                yield {"type": "reasoning", "value": value}
            elif event_type == "error":
                raise value
            else:
                result = value
                break
    finally:
        if not supervisor_task.done():
            supervisor_task.cancel()

    if result is None:
        raise RuntimeError("CrewAI supervisor ended without a result")

    answer = result.raw or ""
    if not answer_parts:
        text = buffer.feed(answer)
        if text:
            answer_parts.append(text)
            yield {"type": "text", "value": text}
    text = buffer.flush()
    if text:
        answer_parts.append(text)
        yield {"type": "text", "value": text}

    await _save_messages(
        conversation_id,
        _append_turn(history, query, answer),
    )
    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
