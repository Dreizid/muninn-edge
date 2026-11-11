from ollama import chat

from models.models import ToolDecision
from tools.registry import TOOL_REGISTRY


def select_tools(chat_history: str, domain: str):
    available_funcs = TOOL_REGISTRY[domain].get("tools")

    tool_specs = "\n".join(
        [
            f"- {fn.__name__}: {fn.__doc__.strip() if fn.__doc__ else 'No docstring provided.'}"
            for fn in available_funcs
        ]
    )

    system_prompt = f"""You are the Tool Selection Specialist for domain: {domain}.
    Available tools:
    {tool_specs}

    Review the user conversation and determine which tools (if any) need to be invoked.
    Explain your reasoning clearly in the rationale field for each tool selected.
    The domain routing has already verified that this domain is required.
    Select the most appropriate tool from the list above. Only return an empty list if absolutely no tool is relevant to the latest query.

    Query: {chat_history}
    """

    response = chat(
        model="qwen2.5:3b-instruct",
        messages=[{"role": "system", "content": system_prompt}],
        format=ToolDecision.model_json_schema(),
        options={"temperature": 0.0},
    )

    return ToolDecision.model_validate_json(response["message"]["content"])
