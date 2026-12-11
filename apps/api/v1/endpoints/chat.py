import json

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from packages.agents.supervisor.langgraph.workflow import stream

router = APIRouter(prefix="/chat", tags=["chat"])


class ChatRequest(BaseModel):
    query: str
    conversation_id: str


@router.post("/stream")
async def stream_chat(body: ChatRequest):
    """Stream the supervisor's reply as Server-Sent Events."""
    async def event_source():
        async for event in stream(body.query, body.conversation_id):
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")
