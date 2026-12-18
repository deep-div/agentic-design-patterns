from typing import Literal

from pydantic import BaseModel


class FinalValue(BaseModel):
    answer: str


class StreamEvent(BaseModel):
    """Fixed schema every framework/pattern's stream() must yield into —
    catches a framework drifting from the shared {type, value} contract
    (typo'd type, wrong value shape) at serialization time instead of
    silently sending malformed SSE to the client."""

    type: Literal["reasoning", "text", "tool_call", "final"]
    value: str | FinalValue

    @classmethod
    def from_raw(cls, event: dict) -> "StreamEvent":
        if event.get("type") == "final":
            return cls(type="final", value=FinalValue(**event["value"]))
        return cls(type=event["type"], value=event["value"])
