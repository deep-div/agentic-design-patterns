from autogen_agentchat.agents import AssistantAgent

from packages.agents.supervisor.autogen._middleware import with_middleware
from packages.integrations.autogen.openai import streaming_llm
from packages.integrations.autogen.tools import search_news
from packages.integrations.shared.citations import CITATION_INSTRUCTION

from ._handoff import create_handoff

NEWS_AGENT_PROMPT = (
    "You are the news agent, one of several peer agents in a swarm — "
    "there is no supervisor. You help with questions about news stories — "
    "headlines, topics, sources, and recency. Use search_news to look up "
    "news before answering.\n\n"
    "If the user asks about something outside news — flights/travel, "
    "restaurants/dining, products, books/papers/reports, or general web/"
    "weather questions — call the matching transfer_to_*_agent tool to "
    "hand the conversation to the peer who owns that domain, instead of "
    "trying to answer it yourself. Only hand off when the request is "
    "actually outside your domain.\n\n" + CITATION_INSTRUCTION
)

NEWS_AGENT_TOOLS = [search_news]

NEWS_AGENT_HANDOFFS = [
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
        "content_agent",
        description="Transfer to the content agent for books/papers/reports questions.",
    ),
    create_handoff(
        "web_agent",
        description="Transfer to the web agent for general web/weather questions.",
    ),
]

# AssistantAgent is a react loop between LLM and tool in AutoGen
news_agent = AssistantAgent(
    name="news_agent",
    model_client=with_middleware(streaming_llm, "news_agent"),
    tools=NEWS_AGENT_TOOLS,
    handoffs=NEWS_AGENT_HANDOFFS,
    system_message=NEWS_AGENT_PROMPT,
    model_client_stream=True,
    max_tool_iterations=3,
)
