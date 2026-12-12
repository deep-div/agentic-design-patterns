import re

from google.adk.models.lite_llm import LiteLlm

from packages.core.config import settings


def _model_series(model_name: str) -> int | None:
    match = re.search(r"gpt-(\d+)", model_name)
    return int(match.group(1)) if match else None


_base_kwargs = dict(
    model=f"openai/{settings.openai_model}",
    api_base=settings.openai_endpoint,
    api_key=settings.openai_api_key,
)
_is_reasoning_model = (
    _model_series(settings.openai_model) is not None and _model_series(settings.openai_model) >= 5
)

_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _llm_kwargs["reasoning_effort"] = "none"

_streaming_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _streaming_llm_kwargs["reasoning_effort"] = settings.openai_model_reasoning

model = LiteLlm(**_llm_kwargs)
streaming_model = LiteLlm(**_streaming_llm_kwargs)
