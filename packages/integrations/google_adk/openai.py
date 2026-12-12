import re

from opentelemetry import _logs as _otel_logs

# google-adk==2.16.1's telemetry module calls
# _logs.get_logger(instrumenting_module_name=..., instrumenting_library_version=...),
# copy-pasted from trace.get_tracer's kwarg names — but get_logger's real
# signature is (name, version, ...), so those kwargs don't exist and the
# import chain for google.adk.models.lite_llm crashes on any opentelemetry-api
# version. Patch get_logger to accept the names ADK actually passes, before
# anything imports lite_llm (and pulls in the broken telemetry module).
_original_get_logger = _otel_logs.get_logger


def _patched_get_logger(*args, instrumenting_module_name=None, instrumenting_library_version=None, **kwargs):
    if instrumenting_module_name is not None:
        kwargs.setdefault("name", instrumenting_module_name)
    if instrumenting_library_version is not None:
        kwargs.setdefault("version", instrumenting_library_version)
    return _original_get_logger(*args, **kwargs)


_otel_logs.get_logger = _patched_get_logger

from google.adk.models.lite_llm import LiteLlm  # noqa: E402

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
    _streaming_llm_kwargs["reasoning_summary"] = "concise"

model = LiteLlm(**_llm_kwargs)
streaming_model = LiteLlm(**_streaming_llm_kwargs)
