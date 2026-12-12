import json
from typing import Any

from pydantic import BaseModel, Field

from packages.core.logger import logger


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


# ADK has no per-agent middleware stack like LangChain/Agent Framework — the
# equivalent is before_model_callback/after_model_callback lists on LlmAgent.
# Iteration counts are keyed by invocation_id (unique per agent run, shared
# across every model call within that run) instead of a contextvar, since
# callbacks here are plain functions rather than context-managed middleware.
_iteration_counts: dict[str, int] = {}


def make_max_iterations_callbacks(max_iterations: int):
    """Returns (before, after) callbacks that cap the agent's reasoning loop
    at max_iterations model calls per run. On the last allowed iteration,
    tools are stripped from the request so the model can't call another tool
    and is forced to answer with whatever it has gathered so far, instead of
    being cut off mid-task."""

    def before(callback_context, llm_request) -> None:
        count = _iteration_counts.get(callback_context.invocation_id, 0)
        if count >= max_iterations - 1:
            llm_request.config.tools = []
        return None

    def after(callback_context, llm_response) -> None:
        # In streaming mode, after_model_callback fires once per streamed
        # token chunk (each with partial=True), then once more for the
        # assembled final response — only that last call represents one
        # actual model turn.
        if llm_response.partial:
            return None
        invocation_id = callback_context.invocation_id
        _iteration_counts[invocation_id] = _iteration_counts.get(invocation_id, 0) + 1
        return None

    return before, after


def reset_iteration_count(callback_context) -> None:
    """after_agent_callback: drop this run's counter once it completes, so
    the invocation_id -> count map doesn't grow unbounded across requests."""
    _iteration_counts.pop(callback_context.invocation_id, None)
    return None


def dedupe_tool_calls_after_model_callback(callback_context, llm_response) -> None:
    """Within a single model turn, if the model calls the same tool more than
    once in the same parallel batch, keep only the first call and drop the
    rest. Calling the same tool again is still allowed on a later iteration —
    this only prevents redundant repeats within one turn."""
    if llm_response.partial:
        return None
    content = llm_response.content
    if not content or not content.parts:
        return None
    seen: set[str] = set()
    deduped = []
    for part in content.parts:
        function_call = getattr(part, "function_call", None)
        if function_call is not None:
            if function_call.name in seen:
                continue
            seen.add(function_call.name)
        deduped.append(part)
    if len(deduped) != len(content.parts):
        content.parts = deduped
    return None


def make_logging_callbacks(agent_name: str):
    """Returns (before, after) callbacks that log every LLM request and
    response made by the agent, including which agent is running and any
    tool calls it made."""

    def before(callback_context, llm_request) -> None:
        logger.info(json.dumps({
            "event": "LLM request",
            "agent": agent_name,
            "contents": _dump_contents(llm_request.contents),
        }, default=str))
        return None

    def after(callback_context, llm_response) -> None:
        _log_response(agent_name, llm_response)
        return None

    return before, after


def _log_response(agent_name: str, llm_response: Any) -> None:
    # Skip streamed token chunks (partial=True) — only the assembled final
    # response for a model call represents a real turn worth logging.
    if llm_response.partial:
        return
    content = llm_response.content
    parts = content.parts if content and content.parts else []
    tool_calls = [
        {"name": fc.name, "args": fc.args}
        for part in parts
        if (fc := getattr(part, "function_call", None)) is not None
    ]
    has_text = any(getattr(part, "text", None) for part in parts)
    if has_text or not tool_calls:
        logger.info(json.dumps({
            "event": "LLM response",
            "agent": agent_name,
            "response_type": "final",
            "parts": _dump_parts(parts),
        }, default=str))
    for tc in tool_calls:
        logger.info(json.dumps({
            "event": "LLM response tool call",
            "agent": agent_name,
            "name": tc["name"],
            "args": tc["args"],
        }, default=str))


def _dump_parts(parts: Any) -> list[dict]:
    dumped = []
    for part in parts:
        entry = {
            "text": getattr(part, "text", None),
            "function_call": getattr(getattr(part, "function_call", None), "name", None),
            "function_response": getattr(getattr(part, "function_response", None), "name", None),
        }
        dumped.append({k: v for k, v in entry.items() if v})
    return dumped


def _dump_contents(contents: Any) -> list[dict]:
    return [
        {"role": content.role, "parts": _dump_parts(content.parts or [])}
        for content in contents
    ]
