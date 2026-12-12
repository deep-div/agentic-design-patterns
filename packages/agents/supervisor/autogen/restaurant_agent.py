from autogen_agentchat.agents import AssistantAgent

from packages.integrations.autogen.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.autogen.openai import llm
from packages.integrations.autogen.tools import search_restaurants

from ._middleware import SubAgentAnswer, with_middleware

RESTAURANT_AGENT_PROMPT = (
    "You are the restaurant agent. You help with questions about "
    "restaurants — cuisines, dishes, vegetarian options, and locations. "
    "Use the search_restaurants tool to look up restaurants before "
    "answering; reason about which queries to run, call the tool, then "
    "answer from the results. If the dataset has nothing relevant, say so "
    "instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

RESTAURANT_AGENT_TOOLS = [search_restaurants]

# Assistant Agent is a react loop between LLM and tool in Autogen
restaurant_agent = AssistantAgent(
    name="restaurant_agent",
    model_client=with_middleware(llm, "restaurant_agent"),
    tools=RESTAURANT_AGENT_TOOLS,
    system_message=RESTAURANT_AGENT_PROMPT,
    output_content_type=SubAgentAnswer,
    max_tool_iterations=2,
)
