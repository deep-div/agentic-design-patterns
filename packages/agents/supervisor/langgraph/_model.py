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
        request_tool_names = [
            tc["name"]
            for message in request.messages
            for tc in getattr(message, "tool_calls", None) or []
        ]
        tools_prefix = f"[{request_tool_names}] " if request_tool_names else ""
        logger.info(
            f"[{self.agent_name}] LLM request: {tools_prefix}messages={_dump_messages(request.messages)}"
        )
        response = handler(request)
        tool_calls = [
            {"name": tc["name"], "args": tc["args"]}
            for message in response.result
            for tc in getattr(message, "tool_calls", None) or []
        ]
        for tc in tool_calls:
            logger.info(
                f"[{self.agent_name}] [{tc['name']}] args={json.dumps(tc['args'], indent=2, default=str)}"
            )
        logger.info(f"[{self.agent_name}] LLM response: messages={_dump_messages(response.result)}")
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



class NoDuplicateToolCallsMiddleware(AgentMiddleware):
    """Within a single model turn, if the model calls the same tool more than
    once in the same parallel batch, keep only the first call and drop the
    rest. Calling the same tool again is still allowed on a later iteration —
    this only prevents redundant repeats within one turn."""

    def wrap_model_call(self, request, handler):
        response = handler(request)
        for message in response.result:
            tool_calls = getattr(message, "tool_calls", None)
            if not tool_calls:
                continue
            seen: set[str] = set()
            deduped = []
            for tc in tool_calls:
                if tc["name"] in seen:
                    continue
                seen.add(tc["name"])
                deduped.append(tc)
            if len(deduped) != len(tool_calls):
                message.tool_calls = deduped
        return response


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