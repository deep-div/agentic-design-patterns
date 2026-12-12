from autogen_agentchat.agents import AssistantAgent

from packages.agents.supervisor.autogen._middleware import with_middleware
from packages.integrations.autogen.openai import streaming_llm
from packages.integrations.autogen.tools import search_restaurants
from packages.integrations.shared.citations import CITATION_INSTRUCTION

from ._handoff import create_handoff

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

RESTAURANT_AGENT_TOOLS = [search_restaurants]

RESTAURANT_AGENT_HANDOFFS = [
    create_handoff(
        "flight_agent",
        description="Transfer to the flight agent for flight/travel questions.",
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
    create_handoff(
        "web_agent",
        description="Transfer to the web agent for general web/weather questions.",
    ),
]

# AssistantAgent is a react loop between LLM and tool in AutoGen
restaurant_agent = AssistantAgent(
    name="restaurant_agent",
    model_client=with_middleware(streaming_llm, "restaurant_agent"),
    tools=RESTAURANT_AGENT_TOOLS,
    handoffs=RESTAURANT_AGENT_HANDOFFS,
    system_message=RESTAURANT_AGENT_PROMPT,
    model_client_stream=True,
    max_tool_iterations=3,
)
