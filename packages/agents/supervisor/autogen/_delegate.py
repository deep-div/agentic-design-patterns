from autogen_agentchat.agents import AssistantAgent
from autogen_core import CancellationToken
from autogen_core.tools import FunctionTool

from packages.integrations.autogen.citations import get_citation_record

from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent


async def _delegate(agent: AssistantAgent, query: str) -> dict:
    """Run a sub-agent on a single self-contained task string, then reset
    it — sub-agents are stateless across delegations, each one only ever
    sees the task string it's handed, never the rest of the conversation."""
    result = await agent.run(task=query)
    structured = result.messages[-1].content
    await agent.on_reset(CancellationToken())
    return {
        "answer": structured.answer,
        "citations": {
            cite_id: record
            for cite_id in structured.cite_ids
            if (record := get_citation_record(cite_id)) is not None
        },
    }


async def _delegate_to_flight_agent(query: str) -> dict:
    return await _delegate(flight_agent, query)


async def _delegate_to_content_agent(query: str) -> dict:
    return await _delegate(content_agent, query)


async def _delegate_to_news_agent(query: str) -> dict:
    return await _delegate(news_agent, query)


async def _delegate_to_restaurant_agent(query: str) -> dict:
    return await _delegate(restaurant_agent, query)


async def _delegate_to_commerce_agent(query: str) -> dict:
    return await _delegate(commerce_agent, query)


delegate_to_flight_agent = FunctionTool(
    _delegate_to_flight_agent,
    name="delegate_to_flight_agent",
    description="Delegate a flight-related question to the flight agent.",
)

delegate_to_content_agent = FunctionTool(
    _delegate_to_content_agent,
    name="delegate_to_content_agent",
    description="Delegate a question about books, papers, or reports to the content agent.",
)

delegate_to_news_agent = FunctionTool(
    _delegate_to_news_agent,
    name="delegate_to_news_agent",
    description="Delegate a news-related question to the news agent.",
)

delegate_to_restaurant_agent = FunctionTool(
    _delegate_to_restaurant_agent,
    name="delegate_to_restaurant_agent",
    description="Delegate a restaurant-related question to the restaurant agent.",
)

delegate_to_commerce_agent = FunctionTool(
    _delegate_to_commerce_agent,
    name="delegate_to_commerce_agent",
    description="Delegate a product/commerce-related question to the commerce agent.",
)
