import re

from agent_framework.openai import OpenAIChatClient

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

_default_options = {}
_streaming_default_options = {}
if _is_reasoning_model:
    _default_options["reasoning"] = {"effort": settings.openai_model_reasoning}
    _streaming_default_options["reasoning"] = {
        "effort": settings.openai_model_reasoning,
        "summary": "concise",
    }

chat_client = OpenAIChatClient(**_base_kwargs)

DEFAULT_OPTIONS = _default_options
STREAMING_DEFAULT_OPTIONS = _streaming_default_options
