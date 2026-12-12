from autogen_agentchat.agents import AssistantAgent

from packages.integrations.autogen.citations import CITATION_FIELD_INSTRUCTION
from packages.integrations.autogen.openai import llm
from packages.integrations.autogen.tools import search_news

from ._middleware import SubAgentAnswer, with_middleware

NEWS_AGENT_PROMPT = (
    "You are the news agent. You help with questions about news stories — "
    "headlines, topics, sources, and recency. Use the search_news tool to "
    "look up news before answering; reason about which queries to run, "
    "call the tool, then answer from the results. If the dataset has "
    "nothing relevant, say so instead of guessing.\n\n" + CITATION_FIELD_INSTRUCTION
)

NEWS_AGENT_TOOLS = [search_news]

# Assistant Agent is a react loop between LLM and tool in Autogen
news_agent = AssistantAgent(
    name="news_agent",
    model_client=with_middleware(llm, "news_agent"),
    tools=NEWS_AGENT_TOOLS,
    system_message=NEWS_AGENT_PROMPT,
    output_content_type=SubAgentAnswer,
    max_tool_iterations=2,
)
