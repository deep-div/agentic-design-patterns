from autogen_agentchat.base import Handoff


def create_handoff(agent_name: str, description: str | None = None) -> Handoff:
    """Build a Handoff config that transfers control to agent_name.

    AutoGen's Swarm team watches each agent's response for a
    transfer_to_<agent_name> tool call and routes the next turn straight
    to that peer — no central router in between. The peer resumes with
    the full shared message history, not a summary.
    """
    return Handoff(
        target=agent_name,
        description=description or f"Transfer the conversation to {agent_name}.",
    )
