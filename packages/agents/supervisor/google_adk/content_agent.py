from google.adk.agents import LlmAgent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.google_adk.openai import model
from packages.integrations.google_adk.tools import search_books, search_papers, search_reports

from ._middleware import (
    SubAgentAnswer,
    dedupe_tool_calls_after_model_callback,
    make_logging_callbacks,
    make_max_iterations_callbacks,
    reset_iteration_count,
)

CONTENT_AGENT_PROMPT = (
    "You are the content agent. You help with questions about books, "
    "research papers, and reports. Reason about which tool(s) fit "
    "the question — search_books, search_papers, or "
    "search_reports — and which queries to run on each, call the relevant "
    "tool(s), then answer from the results. If the datasets have nothing "
    "relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

_max_iter_before, _max_iter_after = make_max_iterations_callbacks(max_iterations=2)
_log_before, _log_after = make_logging_callbacks("content_agent")

# LlmAgent runs the same think/call-tool/observe loop as the other frameworks'
# react agents
content_agent = LlmAgent(
    name="content_agent",
    model=model,
    instruction=CONTENT_AGENT_PROMPT,
    tools=CONTENT_AGENT_TOOLS,
    output_schema=SubAgentAnswer,
    before_model_callback=[_max_iter_before, _log_before],
    after_model_callback=[_log_after, dedupe_tool_calls_after_model_callback, _max_iter_after],
    after_agent_callback=reset_iteration_count,
)
