from langchain.agents import create_agent

from packages.agents.supervisor.langgraph._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
)
from packages.integrations.langchain.citations import CITATION_INSTRUCTION
from packages.integrations.langchain.openai import streaming_llm
from packages.integrations.langchain.tools import weather, web_search

from ._handoff import create_handoff_tool

WEB_AGENT_PROMPT = (
    "You are the web agent, one of several peer agents in a swarm — "
    "there is no supervisor. You handle general web questions and "
    "weather questions — anything that isn't flights, restaurants, "
    "products, books/papers/reports, or news. Use web_search for "
    "current/real-world information and weather for forecasts.\n\n"
    "If the user asks about flights/travel, restaurants/dining, "
    "products, books/papers/reports, or news, call the matching "
    "transfer_to_*_agent tool to hand the conversation to the peer who "
    "owns that domain, instead of trying to answer it yourself. Only "
    "hand off when the request is actually outside your domain.\n\n"
    + CITATION_INSTRUCTION
)

WEB_AGENT_TOOLS = [
    web_search,
    weather,
    create_handoff_tool(
        "flight_agent",
        description="Transfer to the flight agent for flight/travel questions.",
    ),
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
]

# Create agent is a react loop between LLM and tool in langgraph
web_agent = create_agent(
    model=streaming_llm,
    tools=WEB_AGENT_TOOLS,
    system_prompt=WEB_AGENT_PROMPT,
    middleware=[
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("web_agent"),
    ],
    name="web_agent",
)
