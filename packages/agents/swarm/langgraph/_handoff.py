from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command


def create_handoff_tool(agent_name: str, description: str | None = None) -> BaseTool:
    """Build a tool that hands control to agent_name.

    Calling it updates active_agent to agent_name and routes execution
    straight to that peer's node — no central router in between. The
    peer resumes with the full shared message history, not a summary.
    """
    tool_name = f"transfer_to_{agent_name}"
    description = description or f"Transfer the conversation to {agent_name}."

    @tool(tool_name, description=description)
    def handoff_tool(
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        tool_message = ToolMessage(
            content=f"Transferred to {agent_name}.",
            name=tool_name,
            tool_call_id=tool_call_id,
        )
        return Command(
            goto=agent_name,
            graph=Command.PARENT,
            update={
                "messages": state["messages"] + [tool_message],
                "active_agent": agent_name,
            },
        )

    return handoff_tool
