from agent_framework import Agent

from packages.integrations.shared.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.agent_framework.openai import DEFAULT_OPTIONS, chat_client

from ._delegate import delegate_to_content_agent, delegate_to_news_agent
from ._middleware import (
    LLMLoggingMiddleware,
    MaxIterationsMiddleware,
    RunIterationScope,
    SubAgentAnswer,
)

INFO_SUPERVISOR_PROMPT = (
    "You are the info supervisor. You manage two specialists: the news "
    "agent and the content agent. Delegate news-related questions to "
    "delegate_to_news_agent and questions about books, papers, or reports to "
    "delegate_to_content_agent, then combine their results into a single "
    "clear answer. Never answer a domain question yourself without "
    "delegating to the specialist that owns it.\n\n" + CITATION_FIELD_INSTRUCTION
)

INFO_SUPERVISOR_TOOLS = [delegate_to_news_agent, delegate_to_content_agent]

# Agent is a react loop between LLM and tool in Agent Framework
info_supervisor = Agent(
    client=chat_client,
    instructions=INFO_SUPERVISOR_PROMPT,
    tools=INFO_SUPERVISOR_TOOLS,
    default_options={**DEFAULT_OPTIONS, "response_format": SubAgentAnswer},
    middleware=[
        RunIterationScope(),
        MaxIterationsMiddleware(max_iterations=2),
        LLMLoggingMiddleware("info_supervisor"),
    ],
    name="info_supervisor",
)
