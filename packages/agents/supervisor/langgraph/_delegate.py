from langchain_core.tools import tool

from packages.integrations.langchain.citations import get_citation_record

from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent


def _delegate(agent, query: str) -> dict:
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    structured = result["structured_response"]
    return {
        "answer": structured.answer,
        "citations": {
            cite_id: record
            for cite_id in structured.cite_ids
            if (record := get_citation_record(cite_id)) is not None
        },
    }


@tool
def delegate_to_flight_agent(query: str) -> dict:
    """Delegate a flight-related question to the flight agent."""
    return _delegate(flight_agent, query)


@tool
def delegate_to_content_agent(query: str) -> dict:
    """Delegate a question about books, papers, or reports to the content agent."""
    return _delegate(content_agent, query)


@tool
def delegate_to_news_agent(query: str) -> dict:
    """Delegate a news-related question to the news agent."""
    return _delegate(news_agent, query)


@tool
def delegate_to_restaurant_agent(query: str) -> dict:
    """Delegate a restaurant-related question to the restaurant agent."""
    return _delegate(restaurant_agent, query)


@tool
def delegate_to_commerce_agent(query: str) -> dict:
    """Delegate a product/commerce-related question to the commerce agent."""
    return _delegate(commerce_agent, query)
