from muninn.spec import DomainManifest
from ollama import AsyncClient
from pydantic import BaseModel, Field

GENERAL_DOMAIN = "conversational"


class Intent(BaseModel):
    """Classifies the user's intent to determine if a tool is needed."""

    rationale: str = Field(
        description="State what action or knowledge is needed and explicitly name which domain(s) handle it and why."
    )
    user_intent: str = Field(
        description=(
            "A snake_case summary of the action AND the specific entity involved. "
        )
    )
    is_new_topic: bool = Field(
        description=(
            "Set to False if the input is a conversational fragment (e.g., 'how about...', 'what about...'), "
            "uses relative pronouns ('there', 'it'), or applies the previous question to a new location or entity. "
            "Set to True ONLY if the user completely abandons the current thread for a fully formed, unrelated request."
        )
    )

    domain: list[str] = Field(
        min_length=1,
        max_length=3,
        description="Map the current request to one or more relevant domains.",
    )


def _build_system_prompt(domains: list[DomainManifest]) -> str:
    lines = [
        f"- {GENERAL_DOMAIN}: Select for casual chit-chat, greetings, personal opinions, philosophy, jokes, or emotional check-ins."
    ]
    for manifest in domains:
        entry = f"- {manifest.name}: {manifest.description}"
        if manifest.rules:
            entry += f"\n Rules: {manifest.rules}"
        lines.append(entry)

    domain_list = "\n".join(lines)
    return f"""
    You are a routing agent. Map the current request to one or more relevant domains.

    AVAILABLE DOMAINS:
    {domain_list}

    IMPORTANT:
    - 'active_goal' tells you what was discussed previously so you can resolve pronouns like 'there' or 'it'.
    - 'user_intent' MUST describe the NEW action requested in the CURRENT message. 
      For example, if the previous goal was 'query_time', but the user asks 'what are good places to visit?', the new user_intent is 'recommend_places', NOT 'query_time'.
    - If the current message asks for multiple distinct actions or facts, include ALL matching domains in 'domain'.

    CONVERSATIONAL CONTINUATIONS:
    - Prior: "what time is it" -> Message: "how about in japan?"
      is_new_topic: False (applies previous time query to Japan)
      user_intent: "get_time_in_japan"
      domain: ["time"]

    - Prior: "what time is it" -> Message: "turn off the living room lights"
      is_new_topic: True (completely unrelated task)
      user_intent: "control_lights"
      domain: ["homelab"]

    RULES FOR user_intent:
    1. ALWAYS resolve pronouns ("it", "there", "that") into the concrete entity from recent messages.
    2. The user_intent MUST include both the action AND the specific entity name.

    EXAMPLES:
    - User context: time in Japan
      Message: "is it a good place to visit?"
      CORRECT user_intent: "is_japan_a_good_place_to_visit"
      WRONG user_intent: "recommend_places"

    - User context: checking weather in Manila
      Message: "how about tomorrow?"
      CORRECT user_intent: "weather_tomorrow_manila"
      WRONG user_intent: "get_weather"
    """


def _build_intent_schema(domains: list[DomainManifest]) -> dict:
    schema = Intent.model_json_schema()
    available_domains = [GENERAL_DOMAIN, *(m.name for m in domains)]
    schema["properties"]["domain"]["items"]["enum"] = available_domains
    return schema


async def intent_router(
    chat_history: list,
    active_goal: str | None,
    current_prompt: str,
    domains: list[DomainManifest],
    client: AsyncClient,
):
    recent_user_turns = [
        msg["content"] for msg in chat_history if msg.get("role") == "user"
    ][-4:]
    history_block = (
        "\n".join(f"- {turn}" for turn in recent_user_turns)
        if recent_user_turns
        else None
    )

    user_payload = (
        f"Active Context: {active_goal or 'None'}\n\n"
        f"Recent User Messages:\n{history_block}\n\n"
        f'Current Message to Route:\n"{current_prompt}"'
    )

    response = await client.chat(
        model="qwen2.5:3b-instruct",
        messages=[
            {"role": "system", "content": _build_system_prompt(domains)},
            {"role": "user", "content": user_payload},
        ],
        format=_build_intent_schema(domains),
        options={"temperature": 0.0},
    )
    return Intent.model_validate_json(response.get("message").get("content"))
