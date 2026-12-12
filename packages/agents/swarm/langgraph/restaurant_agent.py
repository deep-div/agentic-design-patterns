from langchain.agents import create_agent

from packages.agents.supervisor.langgraph._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
)
from packages.integrations.langchain.citations import CITATION_INSTRUCTION
from packages.integrations.langchain.openai import streaming_llm
from packages.integrations.langchain.tools import search_restaurants

from ._handoff import create_handoff_tool

RESTAURANT_AGENT_PROMPT = (
    "You are the restaurant agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with questions about restaurants — "
    "cuisines, dishes, vegetarian options, and locations. Use "
    "search_restaurants to look up restaurants before answering.\n\n"
    "If the user asks about something outside restaurants — flights/"
    "travel, products, books/papers/reports, news, or general web/"
    "weather questions — call the matching transfer_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

RESTAURANT_AGENT_TOOLS = [
    search_restaurants,
    create_handoff_tool(
        "flight_agent",
        description="Transfer to the flight agent for flight/travel questions.",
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
restaurant_agent = create_agent(
    model=streaming_llm,
    tools=RESTAURANT_AGENT_TOOLS,
    system_prompt=RESTAURANT_AGENT_PROMPT,
    middleware=[
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("restaurant_agent"),
    ],
    name="restaurant_agent",
)
