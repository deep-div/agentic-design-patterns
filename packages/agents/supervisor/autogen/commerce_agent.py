from autogen_agentchat.agents import AssistantAgent

from packages.integrations.autogen.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.autogen.openai import llm
from packages.integrations.autogen.tools import search_products

from ._middleware import SubAgentAnswer, with_middleware

COMMERCE_AGENT_PROMPT = (
    "You are the commerce agent. You help with questions about products — "
    "brands, categories, availability, and pricing. Use the "
    "search_products tool to look up products before answering; reason "
    "about which queries to run, call the tool, then answer from the "
    "results. If the dataset has nothing relevant, say so instead of "
    "guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

COMMERCE_AGENT_TOOLS = [search_products]

# Assistant Agent is a react loop between LLM and tool in Autogen
commerce_agent = AssistantAgent(
    name="commerce_agent",
    model_client=with_middleware(llm, "commerce_agent"),
    tools=COMMERCE_AGENT_TOOLS,
    system_message=COMMERCE_AGENT_PROMPT,
    output_content_type=SubAgentAnswer,
    max_tool_iterations=2,
)
