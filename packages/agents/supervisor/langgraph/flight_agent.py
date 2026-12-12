from langchain.agents import create_agent

from packages.integrations.langchain.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import search_flights

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    ParallelToolCallsMiddleware,
    SubAgentAnswer,
)

FLIGHT_AGENT_PROMPT = (
    "You are the flight agent. You help with flight-related questions — "
    "routes, airlines, schedules, layovers, aircraft, and flight status. "
    "Use the search_flights tool to look up flights before answering; "
    "reason about which queries to run, call the tool, then answer from "
    "the results. If the dataset has nothing relevant, say so instead of "
    "guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

FLIGHT_AGENT_TOOLS = [search_flights]

# Create agent is a react loop between LLM and tool in langgraph
flight_agent = create_agent(
    model=llm,
    tools=FLIGHT_AGENT_TOOLS,
    system_prompt=FLIGHT_AGENT_PROMPT,
    response_format=SubAgentAnswer,
    middleware=[
        MaxIterationsMiddleware(max_iterations=2),
        ParallelToolCallsMiddleware(),
        LLMLoggingMiddleware("flight_agent"),
    ],
    name="flight_agent",
)
