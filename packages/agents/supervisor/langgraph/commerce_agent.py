from langchain.agents import create_agent

from packages.integrations.langchain.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import search_products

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

# Create agent is a react loop between LLM and tool in langgraph
commerce_agent = create_agent(
    model=llm,
    tools=COMMERCE_AGENT_TOOLS,
    system_prompt=COMMERCE_AGENT_PROMPT,
    response_format=SubAgentAnswer,
    middleware=[
        MaxIterationsMiddleware(max_iterations=2),
        ParallelToolCallsMiddleware(),
        LLMLoggingMiddleware("commerce_agent"),
    ],
    name="commerce_agent",
)
