import json

from muninn.spec import ToolDefinition, ToolRequest
from ollama import chat
from pydantic import BaseModel, Field


class ToolDecision(BaseModel):
    """Classifies the correct tool to use for the user's request."""

    rationale: str = Field(
        description="Briefly explain which tool(s) are needed for the request and why."
    )
    tools: list[str] = Field(
        description="List of tools to help with the user's request."
    )


def _build_intent_schema(tools: list[ToolDefinition]) -> dict:
    schema = ToolDecision.model_json_schema()
    schema["properties"]["tools"]["items"]["enum"] = [m.name for m in tools]
    return schema


def select_tools(chat_history: str, domain: str, tools: list[ToolDefinition]):

    tool_map = {tool.name: tool for tool in tools}
    tool_specs = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)
    print(f"[Tool Spec]: {tool_specs}")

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
        format=_build_intent_schema(tools),
        options={"temperature": 0.0},
    )

    decision = ToolDecision.model_validate_json(response["message"]["content"])
    print(f"[Tool Selector Decision]: {decision}")
    unique_tools = list(dict.fromkeys(decision.tools))
    selected_defs = []
    for tool in unique_tools:
        if tool not in tool_map:
            continue
        selected_defs.append(tool_map[tool])
    requests = []
    for definition in selected_defs:
        requests.append(generate_args(chat_history, tool=definition))

    return decision.rationale, requests


def generate_args(prompt: str, tool: ToolDefinition):
    system_prompt = (
        f"You are a precise function-calling argument extractor.\n"
        f"Target Tool: {tool.name}\n"
        f"Tool Description: {tool.description}\n\n"
        f"Task:\n"
        f"Analyze the conversation history and extract the arguments required to call '{tool.name}'.\n\n"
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
        format=tool.arg_schema,
        options={"temperature": 0.0},
    )
    raw_args = json.loads(response["message"]["content"])

    return ToolRequest(tool_name=tool.name, args=raw_args)
