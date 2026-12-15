from functools import partial

from crewai import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.crewai.openai import llm
from packages.integrations.crewai.tools import search_news

from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    ParallelToolCallsMiddleware,
    SubAgentAnswer,
)

NEWS_AGENT_PROMPT = (
    "You are the news agent. You help with questions about news stories — "
    "headlines, topics, sources, and recency. Use the search_news tool to "
    "look up news before answering; reason about which queries to run, "
    "call the tool, then answer from the results. If the dataset has "
    "nothing relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

NEWS_AGENT_TOOLS = [search_news]

middleware = [
    MaxIterationsMiddleware(max_iterations=2, agent_name="news_agent"),
    ParallelToolCallsMiddleware(agent_name="news_agent"),
    LLMLoggingMiddleware("news_agent"),
]

# Create agent is a react loop between LLM and tool in crewai
news_agent = Agent(
    llm=llm,
    tools=NEWS_AGENT_TOOLS,
    backstory=NEWS_AGENT_PROMPT,
    goal="Answer questions about news stories using the search_news tool.",
    max_iter=middleware[0].max_iterations,
    role="news_agent",
    verbose=False,
)

run_news_agent = partial(news_agent.kickoff, response_format=SubAgentAnswer)
