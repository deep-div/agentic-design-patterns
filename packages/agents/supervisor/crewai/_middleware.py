import json
from typing import Any

from crewai.hooks import (
    LLMCallHookContext,
    ToolCallHookContext,
    after_llm_call,
    before_llm_call,
    before_tool_call,
)
from pydantic import BaseModel, Field

from packages.core.logger import logger

_MESSAGE_FIELDS = ("role", "name", "content", "tool_calls")


def _hook(decorator, agent_name: str | None):
    return decorator(agents=[agent_name]) if agent_name else decorator


class SubAgentAnswer(BaseModel):
    """Structured output every sub-agent returns instead of free-form text."""

    answer: str = Field(description="The prose answer to the delegated question.")
    cite_ids: list[str] = Field(
        default_factory=list,
        description=(
            "The cite_id values (from tool results you used) that back claims "
            "in answer. Only include ids that actually appeared in a tool "
            "result's cite_id field this turn."
        ),
    )


class LLMLoggingMiddleware:
    """Logs every LLM request and response made by the agent, including which
    agent is running and any tool calls it made."""

    def __init__(self, agent_name: str) -> None:
        self.agent_name = agent_name

        @before_llm_call(agents=[agent_name])
        def before_model(context: LLMCallHookContext) -> None:
            self._log_request(context)
            return None

        @after_llm_call(agents=[agent_name])
        def after_model(context: LLMCallHookContext) -> None:
            self._log_response(context)
            return None

        @before_tool_call(agents=[agent_name])
        def before_tool(context: ToolCallHookContext) -> None:
            self._log_tool_call(context)
            return None

    def _log_request(self, context) -> None:
        logger.info(json.dumps({
            "event": "LLM request",
            "messages": json.loads(_dump_messages(context.messages)),
        }, default=str))

    def _log_response(self, context) -> None:
        if _has_text(context.response):
            logger.info(json.dumps({
                "event": "LLM response",
                "agent": self.agent_name,
                "response_type": "final",
                "response": context.response,
            }, default=str))

    def _log_tool_call(self, context) -> None:
        logger.info(json.dumps({
            "event": "LLM response tool call",
            "agent": self.agent_name,
            "name": context.tool_name,
            "args": context.tool_input,
        }, default=str))


class MaxIterationsMiddleware:
    """Caps the agent's reasoning loop at max_iterations model calls per run.

    On the last allowed iteration, the model is told it cannot call another
    tool and must answer with whatever it has gathered so far, instead of being
    cut off mid-task. Pass max_iter=middleware.max_iterations to the Agent for
    the hard cap.
    """

    def __init__(self, max_iterations: int, agent_name: str | None = None) -> None:
        self.max_iterations = max_iterations
        self._iterations: dict[int, int] = {}

        @_hook(before_llm_call, agent_name)
        def before_model(context: LLMCallHookContext) -> None:
            # Keep the iteration available to the tool hook as well. CrewAI's
            # LLM hook can modify the prompt, but it does not expose a stable
            # way to remove tools from the current request.
            self._iterations[id(context.agent)] = context.iterations
            self._maybe_strip_tools(context)
            return None

        @_hook(before_tool_call, agent_name)
        def before_tool(context: ToolCallHookContext) -> bool | None:
            # The last allowed model call must be answer-only. Returning False
            # prevents a tool call even if the model ignores the instruction
            # injected by _maybe_strip_tools().
            iteration = self._iterations.get(id(getattr(context, "agent", None)))
            if iteration is not None and iteration >= self.max_iterations - 1:
                return False
            return None

    def _maybe_strip_tools(self, context) -> None:
        if context.iterations >= self.max_iterations - 1:
            notice = (
                "This is your last allowed step. Do not call any more tools. "
                "Answer now using only the information you have already gathered."
            )
            if context.messages and context.messages[-1].get("content") == notice:
                return
            context.messages.append({"role": "user", "content": notice})


class NoDuplicateToolCallsMiddleware:
    """Within a single model turn, if the model calls the same tool more than
    once in the same parallel batch, keep only the first call and drop the
    rest. Calling the same tool again is still allowed on a later iteration —
    this only prevents redundant repeats within one turn."""

    def __init__(self, agent_name: str | None = None) -> None:
        self._seen: dict[int, set[str]] = {}

        @_hook(before_llm_call, agent_name)
        def before_model(context: LLMCallHookContext) -> None:
            self._seen[id(context.agent)] = set()
            return None

        @_hook(before_tool_call, agent_name)
        def before_tool(context: ToolCallHookContext) -> bool | None:
            return self._dedupe(context)

    def _dedupe(self, context) -> bool | None:
        seen = self._seen.setdefault(id(getattr(context, "agent", None)), set())
        if context.tool_name in seen:
            return False
        seen.add(context.tool_name)
        return None


class ParallelToolCallsMiddleware:
    """Enables parallel tool calls only when the request actually has more than
    one tool bound at call time. Must run after MaxIterationsMiddleware (later
    in the middleware list) so it sees the final request — otherwise the forced
    tool-free final call would still carry parallel_tool_calls=True, which the
    API rejects when no tools are present.
    """

    def __init__(self, agent_name: str | None = None) -> None:
        @_hook(before_llm_call, agent_name)
        def before_model(context: LLMCallHookContext) -> None:
            self._maybe_enable_parallel(context)
            return None

    def _maybe_enable_parallel(self, context) -> None:
        params = getattr(context.llm, "additional_params", None)
        if params is None:
            return
        tools = getattr(context.agent, "tools", None) or []
        # CrewAI reuses the same LLM object for the agent's later answer and
        # structured-output calls. Only the first model turn is guaranteed to
        # be a tool-selection request; carrying this flag into a tool-free
        # request makes OpenAI reject the request.
        if len(tools) > 1 and context.iterations == 0:
            params["parallel_tool_calls"] = True
        else:
            params.pop("parallel_tool_calls", None)


def _has_text(content: Any) -> bool:
    """True if content carries actual answer text, not just reasoning or
    function_call blocks. Plain chat-completions content is a str; Responses
    API content (output_version='responses/v1') is a list of typed blocks."""
    if isinstance(content, str):
        return bool(content)
    for block in content or []:
        if block.get("type") == "text" and block.get("text"):
            return True
    return False


def _dump_messages(messages) -> str:
    dumped = [
        {k: v for k, v in m.items() if k in _MESSAGE_FIELDS and v}
        for m in messages
    ]
    return json.dumps(dumped, indent=2, default=str)
