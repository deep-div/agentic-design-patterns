from functools import partial

from crewai import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.crewai.openai import llm
from packages.integrations.crewai.tools import (
    search_books,
    search_papers,
    search_reports,
)

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    ParallelToolCallsMiddleware,
    SubAgentAnswer,
)

CONTENT_AGENT_PROMPT = (
    "You are the content agent. You help with questions about books, "
    "research papers, and reports. Reason about which tool(s) fit "
    "the question — search_books, search_papers, or "
    "search_reports — and which queries to run on each, call the relevant "
    "tool(s), then answer from the results. If the datasets have nothing "
    "relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

CONTENT_AGENT_TOOLS = [search_books, search_papers, search_reports]

middleware = [
    MaxIterationsMiddleware(max_iterations=2, agent_name="content_agent"),
    ParallelToolCallsMiddleware(agent_name="content_agent"),
    LLMLoggingMiddleware("content_agent"),
]

# Create agent is a react loop between LLM and tool in crewai
content_agent = Agent(
    llm=llm,
    tools=CONTENT_AGENT_TOOLS,
    backstory=CONTENT_AGENT_PROMPT,
    goal="Answer questions about books, research papers, and reports using the search tools.",
    max_iter=middleware[0].max_iterations,
    role="content_agent",
    verbose=False,
)

run_content_agent = partial(content_agent.kickoff, response_format=SubAgentAnswer)
