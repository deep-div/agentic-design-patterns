from autogen_agentchat.agents import AssistantAgent

from packages.integrations.autogen.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.autogen.openai import llm
from packages.integrations.autogen.tools import (
    search_books,
    search_papers,
    search_reports,
)

from ._middleware import SubAgentAnswer, with_middleware

CONTENT_AGENT_PROMPT = (
    "You are the content agent. You help with questions about books, "
    "research papers, and reports. Reason about which tool(s) fit "
    "the question — search_books, search_papers, or "
    "search_reports — and which queries to run on each, call the relevant "
    "tool(s), then answer from the results. If the datasets have nothing "
    "relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

# Assistant Agent is a react loop between LLM and tool in Autogen
content_agent = AssistantAgent(
    name="content_agent",
    model_client=with_middleware(llm, "content_agent"),
    tools=CONTENT_AGENT_TOOLS,
    system_message=CONTENT_AGENT_PROMPT,
    output_content_type=SubAgentAnswer,
    max_tool_iterations=2,
)
