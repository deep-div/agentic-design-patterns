from autogen_agentchat.agents import AssistantAgent

from packages.agents.supervisor.autogen._middleware import with_middleware
from packages.integrations.autogen.openai import streaming_llm
from packages.integrations.autogen.tools import search_books, search_papers, search_reports
from packages.integrations.shared.citations import CITATION_INSTRUCTION

from ._handoff import create_handoff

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

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

CONTENT_AGENT_HANDOFFS = [
    create_handoff(
        "flight_agent",
        description="Transfer to the flight agent for flight/travel questions.",
    ),
    create_handoff(
        "restaurant_agent",
        description="Transfer to the restaurant agent for dining/restaurant questions.",
    ),
    create_handoff(
        "commerce_agent",
        description="Transfer to the commerce agent for product questions.",
    ),
    create_handoff(
        "news_agent",
        description="Transfer to the news agent for news questions.",
    ),
    create_handoff(
        "web_agent",
        description="Transfer to the web agent for general web/weather questions.",
    ),
]

# AssistantAgent is a react loop between LLM and tool in AutoGen
content_agent = AssistantAgent(
    name="content_agent",
    model_client=with_middleware(streaming_llm, "content_agent"),
    tools=CONTENT_AGENT_TOOLS,
    handoffs=CONTENT_AGENT_HANDOFFS,
    system_message=CONTENT_AGENT_PROMPT,
    model_client_stream=True,
    max_tool_iterations=3,
)
