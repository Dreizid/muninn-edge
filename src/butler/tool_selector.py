import asyncio
import json

from muninn.spec import ToolDefinition, ToolRequest
from ollama import AsyncClient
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


async def select_tools(
    chat_history: str, domain: str, tools: list[ToolDefinition], client: AsyncClient
):
    if not tools:
        return "No tools to select from.", []

    tool_map = {tool.name: tool for tool in tools}
    tool_specs = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)
    print(f"[Tool Spec]: {tool_specs}")

    system_prompt = (
        f"ROLE: You are the tool-selection router for ONLY the '{domain}' domain.\n"
        f"CONTEXT: The '{domain}' domain is already confirmed for this turn. "
        "Other routers handle any other domains in the user's message.\n\n"
        "RULES:\n"
        f"1. Focus ONLY on the '{domain}' part of the user's request and the '(Intent: ...)' summary.\n"
        f"2. Even if your tools cannot answer the entire prompt, you MUST select any tool that handles the '{domain}' portion.\n"
        "3. Ignore parts of the request that belong to other domains; never return an empty list just because another domain's tool is missing.\n"
        "4. Use the '(Intent: ...)' summary to resolve short follow-ups (e.g., 'How about in Japan?').\n"
        "5. Do not skip a needed tool just because you think you already know the answer.\n"
        f"6. Only return an empty list if NO tool below can help with the '{domain}' portion.\n\n"
        f"AVAILABLE TOOLS:\n{tool_specs}"
    )
    response = await client.chat(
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
    requests = list(
        await asyncio.gather(
            *(
                generate_args(chat_history, tool=definition, client=client)
                for definition in selected_defs
            )
        )
    )

    return decision.rationale, requests


async def generate_args(prompt: str, tool: ToolDefinition, client: AsyncClient):
    properties = tool.arg_schema.get("properties", {})
    required = set(tool.arg_schema.get("required", []))
    param_lines = [
        f"- {name} ({'required' if name in required else 'optional'}): {spec.get('description', '')}"
        for name, spec in properties.items()
    ]
    param_block = "\n".join(param_lines) if param_lines else "- None"

    system_prompt = (
        f"You are a precise function-calling argument extractor.\n"
        f"Target Tool: {tool.name}\n"
        f"Tool Description: {tool.description}\n\n"
        f"Parameters:\n{param_block}\n\n"
        f"Task:\n"
        f"Analyze the conversation history and extract the arguments required to call '{tool.name}'.\n\n"
        f"Strict Rules:\n"
        f"1. Output ONLY valid JSON that strictly adheres to the required schema.\n"
        f"2. Follow each parameter's description strictly (e.g. extract only the exact entity name, not the full question).\n"
        f"3. Extract values directly from the user's explicit statements or clear context in the chat history.\n"
        f"4. Do NOT invent, guess, or assume values for missing information.\n"
        f"5. If an optional parameter is not mentioned, omit it or set it to null as allowed by the schema.\n"
    )

    response = await client.chat(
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
