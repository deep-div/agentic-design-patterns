import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiosqlite
from autogen_agentchat.messages import ModelClientStreamingChunkEvent, ThoughtEvent
from autogen_core import CancellationToken

from packages.integrations.autogen.citations import CitationStreamBuffer, reset_citations

from .supervisor_agent import supervisor

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "autogen_supervisor_conversations.sqlite"

_conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=5)
_conn.execute(
    "CREATE TABLE IF NOT EXISTS conversations (thread_id TEXT PRIMARY KEY, state TEXT NOT NULL)"
)
_conn.commit()


async def _load_state(conversation_id: str) -> dict | None:
    async with aiosqlite.connect(DB_PATH) as conn:
        async with conn.execute(
            "SELECT state FROM conversations WHERE thread_id = ?", (conversation_id,)
        ) as cursor:
            row = await cursor.fetchone()
    return json.loads(row[0]) if row else None


async def _save_state(conversation_id: str, state: dict) -> None:
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(
            "INSERT INTO conversations (thread_id, state) VALUES (?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET state = excluded.state",
            (conversation_id, json.dumps(state, default=str)),
        )
        await conn.commit()


async def _restore(conversation_id: str) -> None:
    """Reset the shared supervisor to a clean slate, then load this
    conversation's prior turns if any exist — the supervisor instance is a
    module-level singleton, so each run must start from the right history."""
    await supervisor.on_reset(CancellationToken())
    state = await _load_state(conversation_id)
    if state is not None:
        await supervisor.load_state(state)


def run(query: str, conversation_id: str) -> str:
    return asyncio.run(_run_async(query, conversation_id))


async def _run_async(query: str, conversation_id: str) -> str:
    await _restore(conversation_id)
    result = await supervisor.run(task=query)
    await _save_state(conversation_id, await supervisor.save_state())
    return result.messages[-1].content


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the supervisor's reasoning headlines and answer text, markers
    already resolved to real links, then a final event with the fully
    collected answer."""
    reset_citations()
    await _restore(conversation_id)
    buffer = CitationStreamBuffer()
    answer_parts: list[str] = []

    async for event in supervisor.run_stream(task=query):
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

    await _save_state(conversation_id, await supervisor.save_state())
    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
