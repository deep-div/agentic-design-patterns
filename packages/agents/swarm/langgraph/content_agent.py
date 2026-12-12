from langchain.agents import create_agent

from packages.agents.supervisor.langgraph._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
)
from packages.integrations.langchain.citations import CITATION_INSTRUCTION
from packages.integrations.langchain.openai import streaming_llm
from packages.integrations.langchain.tools import search_books, search_papers, search_reports

from ._handoff import create_handoff_tool

CONTENT_AGENT_PROMPT = (
    "You are the content agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with questions about books, "
    "research papers, and reports. Reason about which tool(s) fit the "
    "question — search_books, search_papers, or search_reports — and "
    "which queries to run on each.\n\n"
    "If the user asks about something outside books/papers/reports — "
    "flights/travel, restaurants/dining, products, news, or general web/"
    "weather questions — call the matching transfer_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [
    search_books,
    search_papers,
    search_reports,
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
        "news_agent",
        description="Transfer to the news agent for news questions.",
    ),
    create_handoff_tool(
        "web_agent",
        description="Transfer to the web agent for general web/weather questions.",
    ),
]

# Create agent is a react loop between LLM and tool in langgraph
content_agent = create_agent(
    model=streaming_llm,
    tools=CONTENT_AGENT_TOOLS,
    system_prompt=CONTENT_AGENT_PROMPT,
    middleware=[
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("content_agent"),
    ],
    name="content_agent",
)
