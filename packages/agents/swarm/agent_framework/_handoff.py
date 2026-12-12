from agent_framework import Agent
from agent_framework.orchestrations import HandoffBuilder

# Single place to see and edit the whole swarm's handoff graph — add/remove
# an edge here rather than hunting through each agent's file. Targets are
# plain name strings (not Agent objects): add_handoff() resolves strings
# against already-registered participants, so this needs no per-agent
# imports despite describing a full mesh.
HANDOFF_TOPOLOGY: dict[str, list[str]] = {
    "web_agent": ["flight_agent", "restaurant_agent", "commerce_agent", "content_agent", "news_agent"],
    "flight_agent": ["restaurant_agent", "commerce_agent", "content_agent", "news_agent", "web_agent"],
    "restaurant_agent": ["flight_agent", "commerce_agent", "content_agent", "news_agent", "web_agent"],
    "commerce_agent": ["flight_agent", "restaurant_agent", "content_agent", "news_agent", "web_agent"],
    "content_agent": ["flight_agent", "restaurant_agent", "commerce_agent", "news_agent", "web_agent"],
    "news_agent": ["flight_agent", "restaurant_agent", "commerce_agent", "content_agent", "web_agent"],
}


def apply_handoffs(builder: HandoffBuilder, agents_by_name: dict[str, Agent]) -> HandoffBuilder:
    """Wire HANDOFF_TOPOLOGY onto builder, one add_handoff(...) call per
    source agent. Each target's own `description` (set on the Agent itself)
    is reused as its handoff-tool description, so there's one description
    per agent instead of one per source/target pair."""
    for source_name, target_names in HANDOFF_TOPOLOGY.items():
        source = agents_by_name[source_name]
        builder = builder.add_handoff(source, target_names)
    return builder
