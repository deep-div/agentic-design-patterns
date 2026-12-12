from agent_framework import Agent

from packages.agents.supervisor.agent_framework._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
    RunIterationScope,
)
from packages.integrations.agent_framework.openai import STREAMING_DEFAULT_OPTIONS, chat_client
from packages.integrations.agent_framework.tools import search_flights
from packages.integrations.shared.citations import CITATION_INSTRUCTION

FLIGHT_AGENT_DESCRIPTION = "Handles flight-related questions — routes, airlines, schedules, layovers, status."

FLIGHT_AGENT_PROMPT = (
    "You are the flight agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with flight-related questions — "
    "routes, airlines, schedules, layovers, aircraft, and flight status. "
    "Use search_flights to look up flights before answering.\n\n"
    "If the user asks about something outside flights — restaurants/"
    "dining, products, books/papers/reports, news, or general web/"
    "weather questions — call the matching handoff_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

FLIGHT_AGENT_TOOLS = [search_flights]

# Agent is a react loop between LLM and tool in Agent Framework. Handoff
# tools to its peers are wired by HandoffBuilder from _handoff.py's
# centralized HANDOFF_TOPOLOGY, not declared here — see workflow.py.
flight_agent = Agent(
    client=chat_client,
    instructions=FLIGHT_AGENT_PROMPT,
    tools=FLIGHT_AGENT_TOOLS,
    default_options=STREAMING_DEFAULT_OPTIONS,
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("flight_agent"),
    ],
    name="flight_agent",
    description=FLIGHT_AGENT_DESCRIPTION,
    require_per_service_call_history_persistence=True,
)
