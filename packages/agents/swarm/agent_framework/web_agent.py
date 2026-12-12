from agent_framework import Agent

from packages.agents.supervisor.agent_framework._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
    RunIterationScope,
)
from packages.integrations.agent_framework.openai import STREAMING_DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import weather, web_search
from packages.integrations.shared.citations import CITATION_INSTRUCTION

WEB_AGENT_DESCRIPTION = "Handles general web and weather questions outside the other domains."

WEB_AGENT_PROMPT = (
    "You are the web agent, one of several peer agents in a swarm — "
    "there is no supervisor. You handle general web questions and "
    "weather questions — anything that isn't flights, restaurants, "
    "products, books/papers/reports, or news. Use web_search for "
    "current/real-world information and weather for forecasts.\n\n"
    "If the user asks about flights/travel, restaurants/dining, "
    "products, books/papers/reports, or news, call the matching "
    "handoff_to_*_agent tool to hand the conversation to the peer who "
    "owns that domain, instead of trying to answer it yourself. Only "
    "hand off when the request is actually outside your domain.\n\n"
    + CITATION_INSTRUCTION
)

WEB_AGENT_TOOLS = [web_search, weather]

# Agent is a react loop between LLM and tool in Agent Framework. Handoff
# tools to its peers are wired by HandoffBuilder from _handoff.py's
# centralized HANDOFF_TOPOLOGY, not declared here — see workflow.py.
web_agent = Agent(
    client=chat_client,
    instructions=WEB_AGENT_PROMPT,
    tools=WEB_AGENT_TOOLS,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("web_agent"),
    ],
    name="web_agent",
    description=WEB_AGENT_DESCRIPTION,
    require_per_service_call_history_persistence=True,
)
