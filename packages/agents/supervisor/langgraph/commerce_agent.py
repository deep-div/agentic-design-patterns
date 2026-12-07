from langchain.agents import create_agent

from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import search_products

from ._model import with_parallel_tool_calls

COMMERCE_AGENT_PROMPT = (
    "You are the commerce agent. You help with questions about products — "
    "brands, categories, availability, and pricing. Use the "
    "search_products tool to look up products before answering; reason "
    "about which queries to run, call the tool, then answer from the "
    "results. If the dataset has nothing relevant, say so instead of "
    "guessing."
)

COMMERCE_AGENT_TOOLS = [search_products]

commerce_agent = create_agent(
    model=with_parallel_tool_calls(llm, COMMERCE_AGENT_TOOLS),
    tools=COMMERCE_AGENT_TOOLS,
    system_prompt=COMMERCE_AGENT_PROMPT,
    name="commerce_agent",
)
