import json
from typing import Any, AsyncGenerator, Mapping, Optional, Sequence, Union

from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import (
    ChatCompletionClient,
    CreateResult,
    LLMMessage,
    ModelInfo,
    RequestUsage,
)
from autogen_core.tools import Tool, ToolSchema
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


def _dump_messages(messages: Sequence[LLMMessage]) -> str:
    dumped = [
        {k: v for k, v in m.model_dump().items() if k in ("type", "source", "content") and v}
        for m in messages
    ]
    return json.dumps(dumped, indent=2, default=str)


def _response_tool_calls(result: CreateResult) -> list[dict]:
    content = result.content
    if isinstance(content, str):
        return []
    return [{"name": call.name, "args": call.arguments} for call in content]


def _has_text(result: CreateResult) -> bool:
    return isinstance(result.content, str) and bool(result.content)


class LoggingChatCompletionClient(ChatCompletionClient):
    """Wraps a ChatCompletionClient so every request/response it makes is
    logged, tagged with which agent is running and any tool calls made —
    the AutoGen equivalent of LLMLoggingMiddleware's model-call hooks."""

    def __init__(self, inner: ChatCompletionClient, agent_name: str) -> None:
        self._inner = inner
        self._agent_name = agent_name

    def _log_request(self, messages: Sequence[LLMMessage]) -> None:
        logger.info(json.dumps({
            "event": "LLM request",
            "agent": self._agent_name,
            "messages": json.loads(_dump_messages(messages)),
        }, default=str))

    def _log_response(self, result: CreateResult) -> None:
        tool_calls = _response_tool_calls(result)
        if _has_text(result) or not tool_calls:
            logger.info(json.dumps({
                "event": "LLM response",
                "agent": self._agent_name,
                "response_type": "final",
                "content": result.content if isinstance(result.content, str) else str(result.content),
            }, default=str))
        for tc in tool_calls:
            logger.info(json.dumps({
                "event": "LLM response tool call",
                "agent": self._agent_name,
                "name": tc["name"],
                "args": tc["args"],
            }, default=str))

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Union[Tool, str] = "auto",
        json_output: Optional[Union[bool, type[BaseModel]]] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> CreateResult:
        self._log_request(messages)
        result = await self._inner.create(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        )
        self._log_response(result)
        return result

    async def create_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Union[Tool, str] = "auto",
        json_output: Optional[Union[bool, type[BaseModel]]] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> AsyncGenerator[Union[str, CreateResult], None]:
        self._log_request(messages)
        async for chunk in self._inner.create_stream(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        ):
            if isinstance(chunk, CreateResult):
                self._log_response(chunk)
            yield chunk

    def actual_usage(self) -> RequestUsage:
        return self._inner.actual_usage()

    def total_usage(self) -> RequestUsage:
        return self._inner.total_usage()

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._inner.count_tokens(messages, tools=tools)

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._inner.remaining_tokens(messages, tools=tools)

    @property
    def capabilities(self):
        return self._inner.capabilities

    @property
    def model_info(self) -> ModelInfo:
        return self._inner.model_info

    async def close(self) -> None:
        await self._inner.close()


class NoDuplicateToolCallsChatCompletionClient(ChatCompletionClient):
    """Within a single model turn, if the model calls the same tool more
    than once in the same parallel batch, keep only the first call and drop
    the rest. Calling the same tool again is still allowed on a later
    iteration — this only prevents redundant repeats within one turn. The
    AutoGen equivalent of NoDuplicateToolCallsMiddleware, applied at the
    model-client layer since AssistantAgent exposes no per-turn hook."""

    def __init__(self, inner: ChatCompletionClient) -> None:
        self._inner = inner

    @staticmethod
    def _dedupe(result: CreateResult) -> CreateResult:
        content = result.content
        if isinstance(content, str) or not all(isinstance(c, FunctionCall) for c in content):
            return result
        seen: set[str] = set()
        deduped: list[FunctionCall] = []
        for call in content:
            if call.name in seen:
                continue
            seen.add(call.name)
            deduped.append(call)
        if len(deduped) == len(content):
            return result
        return result.model_copy(update={"content": deduped})

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Union[Tool, str] = "auto",
        json_output: Optional[Union[bool, type[BaseModel]]] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> CreateResult:
        result = await self._inner.create(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        )
        return self._dedupe(result)

    async def create_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Union[Tool, str] = "auto",
        json_output: Optional[Union[bool, type[BaseModel]]] = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: Optional[CancellationToken] = None,
    ) -> AsyncGenerator[Union[str, CreateResult], None]:
        async for chunk in self._inner.create_stream(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            json_output=json_output,
            extra_create_args=extra_create_args,
            cancellation_token=cancellation_token,
        ):
            yield self._dedupe(chunk) if isinstance(chunk, CreateResult) else chunk

    def actual_usage(self) -> RequestUsage:
        return self._inner.actual_usage()

    def total_usage(self) -> RequestUsage:
        return self._inner.total_usage()

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._inner.count_tokens(messages, tools=tools)

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return self._inner.remaining_tokens(messages, tools=tools)

    @property
    def capabilities(self):
        return self._inner.capabilities

    @property
    def model_info(self) -> ModelInfo:
        return self._inner.model_info

    async def close(self) -> None:
        await self._inner.close()


def with_middleware(client: ChatCompletionClient, agent_name: str) -> ChatCompletionClient:
    """Wrap a model client with the full middleware stack, in the same
    order as the LangGraph build's `middleware=[...]` list: dedupe first
    (closest to the raw model output), then logging on the outside so it
    logs what the agent actually receives."""
    return LoggingChatCompletionClient(
        NoDuplicateToolCallsChatCompletionClient(client),
        agent_name,
    )
