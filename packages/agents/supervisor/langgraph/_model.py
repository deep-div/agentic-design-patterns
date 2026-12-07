import json
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware.types import AgentMiddleware, AgentState, PrivateStateAttr
from langgraph.channels.untracked_value import UntrackedValue
from langgraph.runtime import Runtime

from packages.core.logger import logger


def _dump_messages(messages) -> str:
    return json.dumps([m.model_dump() for m in messages], indent=2, default=str)


class LLMLoggingMiddleware(AgentMiddleware):
    """Logs every LLM request and response made by the agent, including which
    agent is running and any tool calls it made."""

    def __init__(self, agent_name: str) -> None:
        super().__init__()
        self.agent_name = agent_name

    def wrap_model_call(self, request, handler):
        logger.info(f"[{self.agent_name}] LLM request: messages={_dump_messages(request.messages)}")
        response = handler(request)
        tool_calls = [
            {"name": tc["name"], "args": tc["args"]}
            for message in response.result
            for tc in getattr(message, "tool_calls", None) or []
        ]
        parts = []
        if tool_calls:
            parts.append(f"tools_called={json.dumps(tool_calls, indent=2, default=str)}")
        web_search_call = next((tc for tc in tool_calls if tc["name"] == "web_search"), None)
        if web_search_call:
            parts.append(f"web_search_args={json.dumps(web_search_call['args'], indent=2, default=str)}")
        weather_call = next((tc for tc in tool_calls if tc["name"] == "weather"), None)
        if weather_call:
            parts.append(f"weather_args={json.dumps(weather_call['args'], indent=2, default=str)}")
        prefix = " ".join(parts) + " " if parts else ""
        logger.info(f"[{self.agent_name}] LLM response: {prefix}messages={_dump_messages(response.result)}")
        return response


class _IterationState(AgentState):
    run_iteration_count: NotRequired[Annotated[int, UntrackedValue, PrivateStateAttr]]


class MaxIterationsMiddleware(AgentMiddleware):
    """Caps the agent's reasoning loop at `max_iterations` model calls per run.

    On the last allowed iteration, tools are stripped from the model request so
    the model can't call another tool and is forced to answer with whatever it
    has gathered so far, instead of being cut off mid-task.
    """

    state_schema = _IterationState

    def __init__(self, max_iterations: int) -> None:
        super().__init__()
        self.max_iterations = max_iterations

    def wrap_model_call(self, request, handler):
        iteration = request.state.get("run_iteration_count", 0)
        if iteration >= self.max_iterations - 1:
            request = request.override(tools=[], tool_choice=None)
        return handler(request)

    def after_model(self, state: _IterationState, runtime: Runtime) -> dict[str, Any] | None:
        return {"run_iteration_count": state.get("run_iteration_count", 0) + 1}



class ParallelToolCallsMiddleware(AgentMiddleware):
    """Enables parallel tool calls only when the request actually has more than
    one tool bound at call time. Must run after `MaxIterationsMiddleware` (later
    in the `middleware=[...]` list) so it sees the final, possibly tool-stripped
    request — otherwise the forced tool-free final call would still carry
    `parallel_tool_calls=True`, which the API rejects when no tools are present.
    """

    def wrap_model_call(self, request, handler):
        if len(request.tools) > 1:
            request = request.override(
                model_settings={**request.model_settings, "parallel_tool_calls": True}
            )
        return handler(request)