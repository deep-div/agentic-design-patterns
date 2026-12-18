import json

from google.adk.runners import InMemoryRunner
from google.genai import types

from packages.integrations.shared.citations import get_citation_record

from ._middleware import SubAgentAnswer
from .commerce_agent import commerce_agent
from .content_agent import content_agent
from .flight_agent import flight_agent
from .news_agent import news_agent
from .restaurant_agent import restaurant_agent


async def _delegate(agent, query: str) -> dict:
    """Must always return rather than raise: this runs as a tool call
    alongside other parallel tool calls in the supervisor's turn. ADK can
    execute a batch of tool calls concurrently — one tool raising can abort
    the batch before the *other* calls' results are ever recorded, leaving
    their tool_call_ids permanently unanswered and the next model call
    rejected by the API."""
    try:
        # Sub-agents are stateless: a fresh in-memory runner/session per call
        # so one delegated task never sees another's history.
        runner = InMemoryRunner(agent, app_name=f"delegate-{agent.name}")
        session = await runner.session_service.create_session(
            app_name=runner.app_name, user_id="supervisor"
        )
        message = types.Content(role="user", parts=[types.Part(text=query)])

        structured: SubAgentAnswer | None = None
        async for event in runner.run_async(
            user_id="supervisor", session_id=session.id, new_message=message
        ):
            if not event.is_final_response() or not event.content or not event.content.parts:
                continue
            text = event.content.parts[0].text
            if text:
                structured = SubAgentAnswer.model_validate(json.loads(text))

        if structured is None:
            return {"answer": "", "citations": {}}

        return {
            "answer": structured.answer,
            "citations": {
                cite_id: record
                for cite_id in structured.cite_ids
                if (record := get_citation_record(cite_id)) is not None
            },
        }
    except Exception as exc:
        return {"answer": f"This sub-agent failed to produce an answer: {exc}", "citations": {}}


async def delegate_to_flight_agent(query: str) -> dict:
    """Delegate a flight-related question to the flight agent."""
    return await _delegate(flight_agent, query)


async def delegate_to_content_agent(query: str) -> dict:
    """Delegate a question about books, papers, or reports to the content agent."""
    return await _delegate(content_agent, query)


async def delegate_to_news_agent(query: str) -> dict:
    """Delegate a news-related question to the news agent."""
    return await _delegate(news_agent, query)


async def delegate_to_restaurant_agent(query: str) -> dict:
    """Delegate a restaurant-related question to the restaurant agent."""
    return await _delegate(restaurant_agent, query)


async def delegate_to_commerce_agent(query: str) -> dict:
    """Delegate a product/commerce-related question to the commerce agent."""
    return await _delegate(commerce_agent, query)
