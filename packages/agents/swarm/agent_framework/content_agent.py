from agent_framework import Agent

from packages.agents.supervisor.agent_framework._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
    RunIterationScope,
)
from packages.integrations.agent_framework.openai import STREAMING_DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_books, search_papers, search_reports
from packages.integrations.shared.citations import CITATION_INSTRUCTION

CONTENT_AGENT_DESCRIPTION = "Handles questions about books, research papers, and reports."

CONTENT_AGENT_PROMPT = (
    "You are the content agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with questions about books, "
    "research papers, and reports. Reason about which tool(s) fit the "
    "question — search_books, search_papers, or search_reports — and "
    "which queries to run on each.\n\n"
    "If the user asks about something outside books/papers/reports — "
    "flights/travel, restaurants/dining, products, news, or general web/"
    "weather questions — call the matching handoff_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

# Agent is a react loop between LLM and tool in Agent Framework. Handoff
# tools to its peers are wired by HandoffBuilder from _handoff.py's
# centralized HANDOFF_TOPOLOGY, not declared here — see workflow.py.
content_agent = Agent(
    client=chat_client,
    instructions=CONTENT_AGENT_PROMPT,
    tools=CONTENT_AGENT_TOOLS,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("content_agent"),
    ],
    name="content_agent",
    description=CONTENT_AGENT_DESCRIPTION,
    require_per_service_call_history_persistence=True,
)
