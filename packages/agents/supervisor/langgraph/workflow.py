import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from .supervisor_agent import supervisor

REPO_ROOT = Path(__file__).resolve().parents[4]
STORAGE_DIR = REPO_ROOT / "storage" / "agents"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = STORAGE_DIR / "conversations.sqlite"


def _call_supervisor(state: MessagesState) -> dict:
    result = supervisor.invoke({"messages": state["messages"]})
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


if __name__ == "__main__":
    conversation_id = "demo-conversation-1"
    print(run("I'm traveling with my 2 kids, prefer morning flights, business class only.", conversation_id))
    print(run("Find me a flight to Tokyo.", conversation_id))
