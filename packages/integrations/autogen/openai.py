import re

from autogen_core.models import ModelFamily, ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient

from packages.core.config import settings


def _model_series(model_name: str) -> int | None:
    match = re.search(r"gpt-(\d+)", model_name)
    return int(match.group(1)) if match else None


_is_reasoning_model = (
    _model_series(settings.openai_model) is not None and _model_series(settings.openai_model) >= 5
)

_model_info = ModelInfo(
    vision=False,
    function_calling=True,
    json_output=True,
    family=ModelFamily.GPT_4O,
    structured_output=True,
)

_base_kwargs = dict(
    base_url=settings.openai_endpoint,
    api_key=settings.openai_api_key,
    model=settings.openai_model,
    model_info=_model_info,
)

_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    _llm_kwargs["reasoning_effort"] = "none"

_streaming_llm_kwargs = dict(_base_kwargs)
if _is_reasoning_model:
    if settings.openai_model == "gpt-5.6-luna":
        # luna's gateway deployment rejects reasoning_effort != "none" when
        # tools are attached on /v1/chat/completions — it only allows that
        # combination via /v1/responses, which AutoGen's
        # OpenAIChatCompletionClient does not support. Force "none" here;
        # other gpt-5 series models route straight through to real Chat
        # Completions and don't hit this restriction.
        _streaming_llm_kwargs["reasoning_effort"] = "none"
    else:
        _streaming_llm_kwargs["reasoning_effort"] = settings.openai_model_reasoning

llm = OpenAIChatCompletionClient(**_llm_kwargs)
streaming_llm = OpenAIChatCompletionClient(**_streaming_llm_kwargs)
