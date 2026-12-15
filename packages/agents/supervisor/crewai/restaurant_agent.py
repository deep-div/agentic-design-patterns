from functools import partial

from crewai import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.crewai.openai import llm
from packages.integrations.crewai.tools import search_restaurants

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

middleware = [
    MaxIterationsMiddleware(max_iterations=2, agent_name="restaurant_agent"),
    ParallelToolCallsMiddleware(agent_name="restaurant_agent"),
    LLMLoggingMiddleware("restaurant_agent"),
]

# Create agent is a react loop between LLM and tool in crewai
restaurant_agent = Agent(
    llm=llm,
    tools=RESTAURANT_AGENT_TOOLS,
    backstory=RESTAURANT_AGENT_PROMPT,
    goal="Answer questions about restaurants using the search_restaurants tool.",
    max_iter=middleware[0].max_iterations,
    role="restaurant_agent",
    verbose=False,
)

run_restaurant_agent = partial(restaurant_agent.kickoff, response_format=SubAgentAnswer)
