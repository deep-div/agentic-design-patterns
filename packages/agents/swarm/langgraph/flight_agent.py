from langchain.agents import create_agent

from packages.agents.supervisor.langgraph._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
)
from packages.integrations.langchain.citations import CITATION_INSTRUCTION
from packages.integrations.langchain.openai import streaming_llm
from packages.integrations.langchain.tools import search_flights

from ._handoff import create_handoff_tool

FLIGHT_AGENT_PROMPT = (
    "You are the flight agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with flight-related questions — "
    "routes, airlines, schedules, layovers, aircraft, and flight status. "
    "Use search_flights to look up flights before answering.\n\n"
    "If the user asks about something outside flights — restaurants/"
    "dining, products, books/papers/reports, news, or general web/"
    "weather questions — call the matching transfer_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

FLIGHT_AGENT_TOOLS = [
    search_flights,
    create_handoff_tool(
        "restaurant_agent",
        description="Transfer to the restaurant agent for dining/restaurant questions.",
    ),
    create_handoff_tool(
        "commerce_agent",
        description="Transfer to the commerce agent for product questions.",
    ),
    create_handoff_tool(
        "content_agent",
        description="Transfer to the content agent for books/papers/reports questions.",
    ),
    create_handoff_tool(
        "news_agent",
        description="Transfer to the news agent for news questions.",
    ),
    create_handoff_tool(
        "web_agent",
        description="Transfer to the web agent for general web/weather questions.",
    ),
]

# Create agent is a react loop between LLM and tool in langgraph
flight_agent = create_agent(
    model=streaming_llm,
    tools=FLIGHT_AGENT_TOOLS,
    system_prompt=FLIGHT_AGENT_PROMPT,
    middleware=[
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("flight_agent"),
    ],
    name="flight_agent",
)
