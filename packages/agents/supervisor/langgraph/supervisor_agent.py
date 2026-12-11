from langchain.agents import create_agent
from langchain_core.tools import tool

from packages.integrations.langchain.citations import CITATION_INSTRUCTION, get_citation_record
from packages.integrations.langchain.openai import streaming_llm
from packages.integrations.langchain.tools import weather, web_search

from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent
from ._model import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    NoDuplicateToolCallsMiddleware,
    ParallelToolCallsMiddleware,
)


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


SUPERVISOR_PROMPT = (
    "You are the supervisor agent. You have direct access to web_search "
    "and weather tools for general web and weather questions. For "
    "everything else, delegate to the specialist sub-agent that owns the "
    "domain: delegate_to_flight_agent for flights, delegate_to_content_agent "
    "for books/papers/reports, delegate_to_news_agent for news, "
    "delegate_to_restaurant_agent for restaurants, and "
    "delegate_to_commerce_agent for products. Reason about which tool fits "
    "the question, call it, and combine results into a single clear answer. "
    "Delegate rather than answering domain questions yourself.\n\n"
    "Sub-agents are stateless: each one only sees the single task string "
    "you pass it, not the rest of this conversation. Before calling a "
    "sub-agent tool, write that string as a self-contained task — pull in "
    "every relevant detail the user has given so far in this conversation "
    "(preferences, constraints, prior answers, names, dates, budgets, "
    "etc.) that the sub-agent would need to answer well. Never assume the "
    "sub-agent remembers anything from earlier turns.\n\n"
    "Only describe or attribute results to a tool you actually called this "
    "turn. Never claim you checked the web, a dataset, or any other source "
    "unless you called the matching tool and got a result back — if you "
    "didn't call web_search, don't say you included web results; if you "
    "didn't call a sub-agent, don't claim its domain is covered. Answer "
    "only from what you actually retrieved.\n\n"
    "Every delegate_to_*_agent tool returns a dict: `answer` (the prose) "
    "and `citations` (a map of cite_id to its real url, already resolved). "
    "When you use a fact from `answer` that's backed by one of those "
    "cite_ids, cite it by appending [[cite:<cite_id>]] right after the "
    "claim, using the exact id from `citations`. " + CITATION_INSTRUCTION
)

SUPERVISOR_TOOLS = [
    web_search,
    weather,
    delegate_to_flight_agent,
    delegate_to_content_agent,
    delegate_to_news_agent,
    delegate_to_restaurant_agent,
    delegate_to_commerce_agent,
]

supervisor = create_agent(
    model=streaming_llm,
    tools=SUPERVISOR_TOOLS,
    system_prompt=SUPERVISOR_PROMPT,
    middleware=[
        MaxIterationsMiddleware(max_iterations=3),
        ParallelToolCallsMiddleware(),
        NoDuplicateToolCallsMiddleware(),
        LLMLoggingMiddleware("supervisor_agent"),
    ],
    name="supervisor",
)
