import atexit
import sqlite3
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import aiosqlite
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from packages.integrations.shared.citations import CitationStreamBuffer, reset_citations

from .supervisor_agent import supervisor

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"

# All frameworks/patterns share one conversations.sqlite file, so the same
# raw conversation_id used against two different frameworks must not collide
# in the checkpointer's thread_id namespace.
_THREAD_PREFIX = "langgraph:supervisor:"

TOOL_LABELS = {
    "web_search": "Searching the web",
    "weather": "Checking the weather",
    "delegate_to_flight_agent": "Checking flights",
    "delegate_to_content_agent": "Researching books & papers",
    "delegate_to_news_agent": "Checking the news",
    "delegate_to_restaurant_agent": "Finding restaurants",
    "delegate_to_commerce_agent": "Searching products",
}

def _thread_id(conversation_id: str) -> str:
    return f"{_THREAD_PREFIX}{conversation_id}"


async def _call_supervisor(state: MessagesState, config: RunnableConfig) -> dict:
    # Forward config so the supervisor's nested model/tool calls stay attached
    # to this run's callbacks — required for their tokens to surface via
    # workflow.astream_events().
    result = await supervisor.ainvoke({"messages": state["messages"]}, config)
    return {"messages": result["messages"]}


graph_builder = StateGraph(MessagesState)
graph_builder.add_node("supervisor", _call_supervisor)
graph_builder.add_edge(START, "supervisor")
graph_builder.add_edge("supervisor", END)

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
    """Stream the supervisor's reasoning headlines, tool/sub-agent calls, and
    answer text, markers already resolved to real links, then a final event
    with the fully collected answer."""
    reset_citations()
    config = {"configurable": {"thread_id": _thread_id(conversation_id)}}
    buffer = CitationStreamBuffer()
    async_workflow = await _get_async_workflow()
    answer_parts: list[str] = []

    async for event in async_workflow.astream_events(
        {"messages": [{"role": "user", "content": query}]}, config, version="v2"
    ):
        kind_event = event["event"]

        if kind_event == "on_tool_start":
            # Nested sub-agent tool calls fire their own on_tool_start events too
            # (e.g. the sub-agent's own web_search), so only surface top-level
            # supervisor tool calls — those aren't tagged sub_agent_internal.
            if "sub_agent_internal" in event.get("tags", []):
                continue
            label = TOOL_LABELS.get(event["name"], event["name"])
            yield {"type": "tool_call", "value": label}
            continue

        if kind_event != "on_chat_model_stream":
            continue
        # Nested sub-agent model calls (forced into structured JSON output by
        # their own response_format) also surface here since astream_events
        # traces the whole call tree, not just the supervisor's own model —
        # _delegate.py tags those invocations so we can drop them.
        if "sub_agent_internal" in event.get("tags", []):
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

