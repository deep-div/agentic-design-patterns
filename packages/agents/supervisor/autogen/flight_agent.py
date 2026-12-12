from autogen_agentchat.agents import AssistantAgent

from packages.integrations.autogen.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.autogen.openai import llm
from packages.integrations.autogen.tools import search_flights

from ._middleware import SubAgentAnswer, with_middleware

FLIGHT_AGENT_PROMPT = (
    "You are the flight agent. You help with flight-related questions — "
    "routes, airlines, schedules, layovers, aircraft, and flight status. "
    "Use the search_flights tool to look up flights before answering; "
    "reason about which queries to run, call the tool, then answer from "
    "the results. If the dataset has nothing relevant, say so instead of "
    "guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

FLIGHT_AGENT_TOOLS = [search_flights]

# Assistant Agent is a react loop between LLM and tool in Autogen
flight_agent = AssistantAgent(
    name="flight_agent",
    model_client=with_middleware(llm, "flight_agent"),
    tools=FLIGHT_AGENT_TOOLS,
    system_message=FLIGHT_AGENT_PROMPT,
    output_content_type=SubAgentAnswer,
    max_tool_iterations=2,
)
