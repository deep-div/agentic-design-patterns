def with_parallel_tool_calls(llm, tools):
    """Enable parallel tool calls only when more than one tool is bound."""
    return llm.bind(parallel_tool_calls=True) if len(tools) > 1 else llm
