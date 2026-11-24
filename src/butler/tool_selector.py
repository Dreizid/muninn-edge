from ollama import chat

from butler.models.enums import Domain
from butler.models.models import ToolDecision
from butler.tools.geography import *
from butler.tools.registry import TOOL_REGISTRY, registry
from butler.tools.time.wrapper import get_current_time_tool


def select_tools(chat_history: str, domain: str):
    print(f"[Selector] Domain: {registry._tools}")
    domain_tools = registry.get_by_domain(domain)
    if not domain_tools:
        return []

    SelectionModel = registry.build_selection_model(domain)

    tool_specs = "\n\n".join(tool.to_prompt_spec() for tool in domain_tools)
    print(tool_specs)

    system_prompt = (
        f"You are a precise tool-selection router for the '{domain}' domain.\n"
        "Analyze the user's request and select only the tool(s) needed to answer it.\n"
        "Extract exact arguments strictly from the user's text. Do not guess missing values.\n"
        "If no tool applies, return an empty tools list.\n\n"
        f"Available Tools:\n{tool_specs}"
    )

    response = chat(
        model="qwen2.5:3b-instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chat_history},
        ],
        format=SelectionModel.model_json_schema(),
        options={"temperature": 0.0},
    )

    return SelectionModel.model_validate_json(response["message"]["content"])
