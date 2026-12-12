from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

from .supervisor_agent import supervisor

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file.
# DatabaseSessionService namespaces sessions by (app_name, user_id,
# session_id), so a dedicated app_name keeps this framework's sessions apart
# from the raw conversation_id used against other frameworks' tables.
APP_NAME = "google_adk:supervisor"
USER_ID = "supervisor"

session_service = DatabaseSessionService(db_url=f"sqlite+aiosqlite:///{DB_PATH}")
runner = Runner(agent=supervisor, app_name=APP_NAME, session_service=session_service)


async def _get_or_create_session(conversation_id: str):
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=conversation_id
    )
    if session is None:
        session = await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=conversation_id
        )
    return session


async def run(query: str, conversation_id: str) -> str:
    await _get_or_create_session(conversation_id)
    message = types.Content(role="user", parts=[types.Part(text=query)])
    final_text = ""
    async for event in runner.run_async(
        user_id=USER_ID, session_id=conversation_id, new_message=message
    ):
        if not event.is_final_response() or not event.content or not event.content.parts:
            continue
        for part in event.content.parts:
            if part.text:
                final_text = part.text
    return final_text


def _iter_text_and_reasoning(event: Any) -> Iterator[tuple[str, str]]:
    """Normalize a streamed event's parts into ('text'|'reasoning', delta)
    pairs. Gemini/LiteLLM reasoning deltas carry `thought=True` on the part;
    everything else with text is answer content.

    ADK follows a run of `partial=True` incremental chunks with one final
    `partial=False` event carrying the fully consolidated text/reasoning for
    the turn; skip it here since we already streamed its content as deltas.
    """
    if not event.partial:
        return
    content = event.content
    if not content or not content.parts:
        return
    for part in content.parts:
        if not part.text:
            continue
        yield ("reasoning", part.text) if part.thought else ("text", part.text)


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the supervisor's reasoning headlines and answer text, markers
    already resolved to real links, then a final event with the fully
    collected answer."""
    reset_citations()
    await _get_or_create_session(conversation_id)
    message = types.Content(role="user", parts=[types.Part(text=query)])
    buffer = CitationStreamBuffer()
    answer_parts: list[str] = []

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=conversation_id,
        new_message=message,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
        for kind, delta in _iter_text_and_reasoning(event):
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

    yield {"type": "final", "value": {"answer": "".join(answer_parts)}}
