from google.adk.agents import LlmAgent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.google_adk.openai import model
from packages.integrations.google_adk.tools import search_news

from ._middleware import (
    SubAgentAnswer,
    dedupe_tool_calls_after_model_callback,
    make_logging_callbacks,
    make_max_iterations_callbacks,
    reset_iteration_count,
)

NEWS_AGENT_PROMPT = (
    "You are the news agent. You help with questions about news stories — "
    "headlines, topics, sources, and recency. Use the search_news tool to "
    "look up news before answering; reason about which queries to run, "
    "call the tool, then answer from the results. If the dataset has "
    "nothing relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

NEWS_AGENT_TOOLS = [search_news]

_max_iter_before, _max_iter_after = make_max_iterations_callbacks(max_iterations=2)
_log_before, _log_after = make_logging_callbacks("news_agent")

# LlmAgent runs the same think/call-tool/observe loop as the other frameworks'
# react agents
news_agent = LlmAgent(
    name="news_agent",
    model=model,
    instruction=NEWS_AGENT_PROMPT,
    tools=NEWS_AGENT_TOOLS,
    output_schema=SubAgentAnswer,
    before_model_callback=[_max_iter_before, _log_before],
    after_model_callback=[_log_after, dedupe_tool_calls_after_model_callback, _max_iter_after],
    after_agent_callback=reset_iteration_count,
)
