from functools import partial

from crewai import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.crewai.openai import llm
from packages.integrations.crewai.tools import search_products

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    ParallelToolCallsMiddleware,
    SubAgentAnswer,
)

COMMERCE_AGENT_PROMPT = (
    "You are the commerce agent. You help with questions about products — "
    "brands, categories, availability, and pricing. Use the "
    "search_products tool to look up products before answering; reason "
    "about which queries to run, call the tool, then answer from the "
    "results. If the dataset has nothing relevant, say so instead of "
    "guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

COMMERCE_AGENT_TOOLS = [search_products]

middleware = [
    MaxIterationsMiddleware(max_iterations=2, agent_name="commerce_agent"),
    ParallelToolCallsMiddleware(agent_name="commerce_agent"),
    LLMLoggingMiddleware("commerce_agent"),
]

# Create agent is a react loop between LLM and tool in crewai
commerce_agent = Agent(
    llm=llm,
    tools=COMMERCE_AGENT_TOOLS,
    backstory=COMMERCE_AGENT_PROMPT,
    goal="Answer questions about products using the search_products tool.",
    max_iter=middleware[0].max_iterations,
    role="commerce_agent",
    verbose=False,
)

run_commerce_agent = partial(commerce_agent.kickoff, response_format=SubAgentAnswer)
