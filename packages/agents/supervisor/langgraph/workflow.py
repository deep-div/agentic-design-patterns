import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from packages.integrations.langchain.citations import CitationStreamBuffer, reset_citations

from .supervisor_agent import supervisor

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"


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

_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(_conn)

workflow = graph_builder.compile(checkpointer=checkpointer)


def run(query: str, conversation_id: str) -> str:
    config = {"configurable": {"thread_id": conversation_id}}
    result = workflow.invoke({"messages": [{"role": "user", "content": query}]}, config)
    return result["messages"][-1].content


async def stream(query: str, conversation_id: str) -> AsyncIterator[dict[str, Any]]:
    """Stream the supervisor's answer token-by-token."""
    reset_citations()
    config = {"configurable": {"thread_id": conversation_id}}
    buffer = CitationStreamBuffer()

    async for event in workflow.astream_events(
        {"messages": [{"role": "user", "content": query}]}, config, version="v2"
    ):
        if event["event"] != "on_chat_model_stream":
            continue
        content = event["data"]["chunk"].content
        if not content:
            continue
        for kind, value in buffer.feed(content):
            yield {"type": kind, "value": value}

    for kind, value in buffer.flush():
        yield {"type": kind, "value": value}

