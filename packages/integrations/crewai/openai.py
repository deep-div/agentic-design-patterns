import re

from crewai import LLM

from packages.core.config import settings


def _model_series(model_name: str) -> int | None:
    match = re.search(r"gpt-(\d+)", model_name)
    return int(match.group(1)) if match else None


_base_kwargs = dict(
    base_url=settings.openai_endpoint,
    api_key=settings.openai_api_key,
    model=f"openai/{settings.openai_model}",
)
_is_reasoning_model = (
    _model_series(settings.openai_model) is not None and _model_series(settings.openai_model) >= 5
)

_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _llm_kwargs["additional_params"] = {
        "reasoning": {
            "effort": "none",
        }
    }

_streaming_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _streaming_llm_kwargs["additional_params"] = {
        "reasoning": {
            "effort": settings.openai_model_reasoning,
            "summary": "concise",
        }
    }

llm = LLM(**_llm_kwargs, api="responses")
streaming_llm = LLM(**_streaming_llm_kwargs, api="responses", stream=True)
