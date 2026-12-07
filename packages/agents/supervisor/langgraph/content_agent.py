from langchain.agents import create_agent

from packages.integrations.langchain.openai import llm
from packages.integrations.langchain.tools import (
    search_articles,
    search_books,
    search_papers,
    search_reports,
)

from ._model import with_parallel_tool_calls

CONTENT_AGENT_PROMPT = (
    "You are the content agent. You help with questions about articles, "
    "books, research papers, and reports. Reason about which tool(s) fit "
    "the question — search_articles, search_books, search_papers, or "
    "search_reports — and which queries to run on each, call the relevant "
    "tool(s), then answer from the results. If the datasets have nothing "
    "relevant, say so instead of guessing."
)

CONTENT_AGENT_TOOLS = [search_articles, search_books, search_papers, search_reports]

content_agent = create_agent(
    model=with_parallel_tool_calls(llm, CONTENT_AGENT_TOOLS),
    tools=CONTENT_AGENT_TOOLS,
    system_prompt=CONTENT_AGENT_PROMPT,
    name="content_agent",
)
