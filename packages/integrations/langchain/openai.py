import re

from langchain_openai import ChatOpenAI

from packages.core.config import settings


def _model_series(model_name: str) -> int | None:
    match = re.search(r"gpt-(\d+)", model_name)
    return int(match.group(1)) if match else None


_base_kwargs = dict(
    base_url=settings.openai_endpoint,
    api_key=settings.openai_api_key,
    model=settings.openai_model,
)
_is_reasoning_model = (
    _model_series(settings.openai_model) is not None and _model_series(settings.openai_model) >= 5
)

_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _llm_kwargs["reasoning_effort"] = "none"

_streaming_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _streaming_llm_kwargs["reasoning"] = {
        "effort": settings.openai_model_reasoning,
        "summary": "concise",
    }
    _streaming_llm_kwargs["output_version"] = "responses/v1"

llm = ChatOpenAI(**_llm_kwargs)
streaming_llm = ChatOpenAI(**_streaming_llm_kwargs, streaming=True)
