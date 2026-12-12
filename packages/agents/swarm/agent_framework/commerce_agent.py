from agent_framework import Agent

from packages.agents.supervisor.agent_framework._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
    RunIterationScope,
)
from packages.integrations.agent_framework.openai import STREAMING_DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_products
from packages.integrations.shared.citations import CITATION_INSTRUCTION

COMMERCE_AGENT_DESCRIPTION = "Handles questions about products — brands, categories, availability, and pricing."

COMMERCE_AGENT_PROMPT = (
    "You are the commerce agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with questions about products — "
    "brands, categories, availability, and pricing. Use search_products "
    "to look up products before answering.\n\n"
    "If the user asks about something outside products — flights/travel, "
    "restaurants/dining, books/papers/reports, news, or general web/"
    "weather questions — call the matching handoff_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

COMMERCE_AGENT_TOOLS = [search_products]

# Agent is a react loop between LLM and tool in Agent Framework. Handoff
# tools to its peers are wired by HandoffBuilder from _handoff.py's
# centralized HANDOFF_TOPOLOGY, not declared here — see workflow.py.
commerce_agent = Agent(
    client=chat_client,
    instructions=COMMERCE_AGENT_PROMPT,
    tools=COMMERCE_AGENT_TOOLS,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("commerce_agent"),
    ],
    name="commerce_agent",
    description=COMMERCE_AGENT_DESCRIPTION,
    require_per_service_call_history_persistence=True,
)
