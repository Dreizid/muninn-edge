from ollama import chat

from butler.models.enums import Domain
from butler.models.models import ToolDecision, ToolSelection
from butler.tools.geography import *
from butler.tools.registry import TOOL_REGISTRY, registry
from butler.tools.time.wrapper import get_current_time_tool
from butler.tools.weather.wrapper import get_current_weather_tool


def select_tools(chat_history: str, domain: str):
    domain_tools = registry.get_by_domain(domain)
    if not domain_tools:
        return []

    SelectionModel = registry.build_selection_model(domain)

    tool_specs = "\n".join(f"- {tool.name}: {tool.description}" for tool in domain_tools)

    system_prompt = (
        f"You are a precise tool-selection router for the '{domain}' domain.\n"
        "Select ONLY the tool name(s) needed to answer the user's request.\n"
        "Do not include tools that do not apply (for example, do not select a country tool for a city question).\n"
        "Do not skip a needed tool just because you already know the answer.\n"
        "Only return an empty tools list if none of the available tools can answer the request.\n\n"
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

    tools = SelectionModel.model_validate_json(response["message"]["content"])
    unique_tools = list(dict.fromkeys(tools.tools))
    args = generate_args(chat_history, tools=unique_tools)

    return ToolSelection(rationale=tools.rationale, tools=args)


def generate_args(prompt: str, tools: list[str]):
    schemas = []
    for tool in tools:
        tool_info = registry.get_tool(tool)
        call_schema = tool_info.call_schema

        system_prompt = (
            f"You are a precise function-calling argument extractor.\n"
            f"Target Tool: {tool}\n"
            f"Tool Description: {tool_info.description}\n\n"
            f"Task:\n"
            f"Analyze the conversation history and extract the arguments required to call '{tool}'.\n\n"
            f"Strict Rules:\n"
            f"1. Output ONLY valid JSON that strictly adheres to the required schema.\n"
            f"2. Extract values directly from the user's explicit statements or clear context in the chat history.\n"
            f"3. Do NOT invent, guess, or assume values for missing information.\n"
            f"4. If an optional parameter is not mentioned, omit it or set it to null as allowed by the schema.\n"
        )

        response = chat(
            model="qwen2.5:3b-instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            format=call_schema.model_json_schema(),
            options={"temperature": 0.0},
        )
        schemas.append(call_schema.model_validate_json(response["message"]["content"]))

    return schemas
