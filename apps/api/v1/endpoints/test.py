from typing import Literal, Optional

from fastapi import APIRouter, Form, HTTPException
from fastapi.concurrency import run_in_threadpool

from tests.test_chat_streams import run_chat_stream_checks


router = APIRouter(prefix="/test", tags=["tests"])


@router.post("/chat/streams")
async def test_chat_streams(
    framework: Optional[
        Literal[
            "",
            "langgraph",
            "autogen",
            "crewai",
            "agent_framework",
            "google_adk",
        ]
    ] = Form(""),
    pattern: Optional[Literal["", "supervisor", "swarm"]] = Form(""),
) -> dict:
    """Run all checks, or only the selected framework/pattern combination."""
    try:
        return await run_in_threadpool(
            run_chat_stream_checks,
            framework,
            pattern,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
