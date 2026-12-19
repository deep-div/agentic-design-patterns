from langchain_core.tools import tool

from packages.integrations.shared.citations import get_citation_record

from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent


def _delegate(agent, query: str) -> dict:
    """Must always return rather than raise: this runs as a tool call
    alongside other parallel tool calls in the supervisor's turn. LangGraph's
    ToolNode executes a batch concurrently — one tool raising can abort the
    batch before the *other* calls' results are ever recorded, leaving their
    tool_call_ids permanently unanswered and the next model call rejected by
    the API."""
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config={"tags": ["sub_agent_internal"]},
        )
        structured = result["structured_response"]
        return {
            "answer": structured.answer,
            "citations": {
                cite_id: record
                for cite_id in structured.cite_ids
                if (record := get_citation_record(cite_id)) is not None
            },
        }
    except Exception as exc:
        return {"answer": f"This sub-agent failed to produce an answer: {exc}", "citations": {}}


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


# Imported down here, after the leaf delegate tools above are defined, since
# the travel/info supervisors import those same tools from this module —
# importing them any earlier would be a circular import.
from .supervisor_info_agent import info_supervisor  # noqa: E402
from .supervisor_travel_agent import travel_supervisor  # noqa: E402


@tool
def delegate_to_travel_supervisor(query: str) -> dict:
    """Delegate a flight or restaurant question to the travel supervisor, who
    manages the flight and restaurant specialists."""
    return _delegate(travel_supervisor, query)


@tool
def delegate_to_info_supervisor(query: str) -> dict:
    """Delegate a news, book, paper, or report question to the info
    supervisor, who manages the news and content specialists."""
    return _delegate(info_supervisor, query)
