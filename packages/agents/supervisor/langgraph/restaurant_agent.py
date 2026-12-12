from langchain.agents import create_agent

from packages.integrations.langchain.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import search_restaurants

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    ParallelToolCallsMiddleware,
    SubAgentAnswer,
)

RESTAURANT_AGENT_PROMPT = (
    "You are the restaurant agent. You help with questions about "
    "restaurants — cuisines, dishes, vegetarian options, and locations. "
    "Use the search_restaurants tool to look up restaurants before "
    "answering; reason about which queries to run, call the tool, then "
    "answer from the results. If the dataset has nothing relevant, say so "
    "instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

RESTAURANT_AGENT_TOOLS = [search_restaurants]

# Create agent is a react loop between LLM and tool in langgraph
restaurant_agent = create_agent(
    model=llm,
    tools=RESTAURANT_AGENT_TOOLS,
    system_prompt=RESTAURANT_AGENT_PROMPT,
    response_format=SubAgentAnswer,
    middleware=[
        MaxIterationsMiddleware(max_iterations=2),
        ParallelToolCallsMiddleware(),
        LLMLoggingMiddleware("restaurant_agent"),
    ],
    name="restaurant_agent",
)
