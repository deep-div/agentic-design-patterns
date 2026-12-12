import atexit
import sqlite3
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, NotRequired

import aiosqlite
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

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

# All frameworks/patterns share one conversations.sqlite file, so the same
# raw conversation_id used against two different frameworks must not collide
# in the checkpointer's thread_id namespace.
_THREAD_PREFIX = "langgraph:swarm:"


def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


DEFAULT_AGENT = "web_agent"

AGENTS = {
    "flight_agent": flight_agent,
    "restaurant_agent": restaurant_agent,
    "commerce_agent": commerce_agent,
    "content_agent": content_agent,
    "news_agent": news_agent,
    "web_agent": web_agent,
}


class SwarmState(MessagesState):
    # Which peer is currently in control; persisted across turns via the
    # checkpointer so a new user message resumes with the last-active peer
    # instead of always restarting at DEFAULT_AGENT.
    active_agent: NotRequired[str]


def _entry(state: SwarmState) -> str:
    return state.get("active_agent") or DEFAULT_AGENT


graph_builder = StateGraph(SwarmState)
for name, agent in AGENTS.items():
    graph_builder.add_node(name, agent)
    graph_builder.add_edge(name, END)
graph_builder.add_conditional_edges(START, _entry, list(AGENTS))

_conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=5)
atexit.register(_conn.close)
checkpointer = SqliteSaver(_conn)

workflow = graph_builder.compile(checkpointer=checkpointer)

_async_conn: aiosqlite.Connection | None = None
_async_workflow = None


async def _get_async_workflow():
    global _async_conn, _async_workflow
    if _async_workflow is None:
        _async_conn = await aiosqlite.connect(DB_PATH)
        async_checkpointer = AsyncSqliteSaver(_async_conn)
        _async_workflow = graph_builder.compile(checkpointer=async_checkpointer)
    return _async_workflow


def run(query: str, conversation_id: str) -> str:
    config = {"configurable": {"thread_id": _thread_id(conversation_id)}}
    result = workflow.invoke({"messages": [{"role": "user", "content": query}]}, config)
    return result["messages"][-1].content


def _iter_text_and_reasoning(content: Any) -> Iterator[tuple[str, str]]:
    """Normalize a chunk's content into ('text'|'reasoning', delta) pairs.
    Plain chat-completions chunks carry content as a str; Responses API
    chunks (output_version='responses/v1') carry a list of typed blocks."""
    if isinstance(content, str):
        if content:
            yield ("text", content)
        return
    for block in content or []:
        block_type = block.get("type")
        if block_type == "text":
            delta = block.get("text") or ""
            if delta:
                yield ("text", delta)
        elif block_type == "reasoning":
            for summary in block.get("summary") or []:
                delta = summary.get("text") or ""
                if delta:
                    yield ("reasoning", delta)


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the active peer's reasoning headlines and answer text, markers
    already resolved to real links, then a final event with the fully
    collected answer."""
    reset_citations()
    config = {"configurable": {"thread_id": _thread_id(conversation_id)}}
    buffer = CitationStreamBuffer()
    async_workflow = await _get_async_workflow()
    answer_parts: list[str] = []

    async for event in async_workflow.astream_events(
        {"messages": [{"role": "user", "content": query}]}, config, version="v2"
    ):
        if event["event"] != "on_chat_model_stream":
            continue
        content = event["data"]["chunk"].content
        for kind, delta in _iter_text_and_reasoning(content):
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
