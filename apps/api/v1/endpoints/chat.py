import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from packages.agents.supervisor.langgraph.workflow import stream as langgraph_supervisor_stream
from packages.agents.swarm.langgraph.workflow import stream as langgraph_swarm_stream

router = APIRouter(prefix="/chat", tags=["chat"])

# Nested by framework so adding a new framework (e.g. autogen) is just a new
# top-level key, without touching the patterns already registered under
# langgraph.
STREAMERS = {
    "langgraph": {
        "supervisor": langgraph_supervisor_stream,
        "swarm": langgraph_swarm_stream,
    },
}


class ChatRequest(BaseModel):
    query: str
    conversation_id: str
    framework: Literal["langgraph"] = "langgraph"
    pattern: Literal["supervisor", "swarm"] = "supervisor"


@router.post("/stream")
async def stream_chat(body: ChatRequest):
    """Stream the selected framework/pattern's reply as Server-Sent Events."""
    patterns = STREAMERS.get(body.framework)
    agent_stream = patterns.get(body.pattern) if patterns else None
    if agent_stream is None:
        raise HTTPException(
            status_code=400,
            detail=f"No '{body.pattern}' pattern registered for framework '{body.framework}'.",
        )

    async def event_source():
        async for event in agent_stream(body.query, body.conversation_id):
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")
