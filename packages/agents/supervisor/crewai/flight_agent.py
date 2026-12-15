from functools import partial

from crewai import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.crewai.openai import llm
from packages.integrations.crewai.tools import search_flights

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

middleware = [
    MaxIterationsMiddleware(max_iterations=2, agent_name="flight_agent"),
    ParallelToolCallsMiddleware(agent_name="flight_agent"),
    LLMLoggingMiddleware("flight_agent"),
]

# Create agent is a react loop between LLM and tool in crewai
flight_agent = Agent(
    llm=llm,
    tools=FLIGHT_AGENT_TOOLS,
    backstory=FLIGHT_AGENT_PROMPT,
    goal="Answer flight-related questions using the search_flights tool.",
    max_iter=middleware[0].max_iterations,
    role="flight_agent",
    verbose=False,
)

run_flight_agent = partial(flight_agent.kickoff, response_format=SubAgentAnswer)
