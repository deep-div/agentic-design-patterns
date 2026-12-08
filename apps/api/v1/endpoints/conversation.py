import random

from fastapi import APIRouter, HTTPException

from packages.agents.supervisor.langgraph.workflow import checkpointer, workflow

router = APIRouter(prefix="/conversation", tags=["conversation"])


def _thread_ids() -> list[str]:
    """All distinct thread_ids (conversation ids) persisted in the checkpointer."""
    return list({
        ct.config["configurable"]["thread_id"]
        for ct in checkpointer.list(None)
    })


def _serialize_message(m) -> dict:
    entry = {"role": m.type, "content": m.content}
    tool_calls = getattr(m, "tool_calls", None)
    if tool_calls:
        entry["tool_calls"] = [
            {"id": tc["id"], "name": tc["name"], "args": tc["args"]}
            for tc in tool_calls
        ]
    if m.type == "tool":
        entry["tool_name"] = m.name
        entry["tool_call_id"] = m.tool_call_id
    return entry


def _serialize(conversation_id: str, messages: list) -> dict:
    return {
        "conversation_id": conversation_id,
        "messages": [_serialize_message(m) for m in messages],
    }


@router.get("")
async def get_conversation(id: str | None = None) -> dict:
    """Read a conversation by id, or a random one if no id is given."""
    conversation_id = id
    if conversation_id is None:
        ids = _thread_ids()
        if not ids:
            raise HTTPException(status_code=404, detail="No conversations found")
        conversation_id = random.choice(ids)

    state = workflow.get_state({"configurable": {"thread_id": conversation_id}})
    messages = state.values.get("messages")
    if not messages:
        raise HTTPException(status_code=404, detail=f"Conversation '{conversation_id}' not found")

    return _serialize(conversation_id, messages)


@router.delete("")
async def delete_conversations() -> dict:
    """Delete every conversation currently persisted in the checkpointer."""
    ids = _thread_ids()
    for conversation_id in ids:
        checkpointer.delete_thread(conversation_id)
    return {"status": "ok", "deleted": len(ids)}
