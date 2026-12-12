from autogen_agentchat.agents import AssistantAgent

from packages.agents.supervisor.autogen._middleware import with_middleware
from packages.integrations.autogen.openai import streaming_llm
from packages.integrations.autogen.tools import weather, web_search
from packages.integrations.shared.citations import CITATION_INSTRUCTION

from ._handoff import create_handoff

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

WEB_AGENT_TOOLS = [web_search, weather]

WEB_AGENT_HANDOFFS = [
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
        "news_agent",
        description="Transfer to the news agent for news questions.",
    ),
]

# AssistantAgent is a react loop between LLM and tool in AutoGen
web_agent = AssistantAgent(
    name="web_agent",
    model_client=with_middleware(streaming_llm, "web_agent"),
    tools=WEB_AGENT_TOOLS,
    handoffs=WEB_AGENT_HANDOFFS,
    system_message=WEB_AGENT_PROMPT,
    model_client_stream=True,
    max_tool_iterations=3,
)
