from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client

from ._delegate import delegate_to_flight_agent, delegate_to_restaurant_agent
from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    RunIterationScope,
    SubAgentAnswer,
)

TRAVEL_SUPERVISOR_PROMPT = (
    "You are the travel supervisor. You manage two specialists: the flight "
    "agent and the restaurant agent. Delegate flight-related questions to "
    "delegate_to_flight_agent and restaurant-related questions to "
    "delegate_to_restaurant_agent, then combine their results into a single "
    "clear answer. Never answer a domain question yourself without "
    "delegating to the specialist that owns it.\n\n" + CITATION_FIELD_INSTRUCTION
)

TRAVEL_SUPERVISOR_TOOLS = [delegate_to_flight_agent, delegate_to_restaurant_agent]

# Agent is a react loop between LLM and tool in Agent Framework
travel_supervisor = Agent(
    client=chat_client,
    instructions=TRAVEL_SUPERVISOR_PROMPT,
    tools=TRAVEL_SUPERVISOR_TOOLS,
    default_options={**DEFAULT_OPTIONS, "response_format": SubAgentAnswer},
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("travel_supervisor"),
    ],
    name="travel_supervisor",
)
