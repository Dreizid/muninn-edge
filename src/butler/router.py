from ollama import chat

from butler.models.models import Intent
from butler.tools.registry import domain_descriptions

ROUTER_SYSTEM_PROMPT = f"""
You are a routing agent. Map the current request to a domain.

AVAILABLE DOMAINS:
{domain_descriptions}

IMPORTANT:
- 'active_goal' tells you what was discussed previously so you can resolve pronouns like 'there' or 'it'.
- 'user_intent' MUST describe the NEW action requested in the CURRENT message. 
  For example, if the previous goal was 'query_time', but the user asks 'what are good places to visit?', the new user_intent is 'recommend_places', NOT 'query_time'.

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


def intent_router(chat_history: list, active_goal: str | None, current_prompt: str):
    recent_user_turns = [
        msg["content"] for msg in chat_history if msg.get("role") == "user"
    ][-4:]

    user_payload = f"""
        Active Context: {active_goal or "None"}

        Recent User Messages:
        {chr(10).join(f"- {turn}" for turn in recent_user_turns) if recent_user_turns else "None"}

        Current Message to Route:
        "{current_prompt}"
                    """

    router_messages = [
        {
            "role": "system",
            "content": ROUTER_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_payload,
        },
    ]

    response = chat(
        model="qwen2.5:3b-instruct",
        messages=router_messages,
        format=Intent.model_json_schema(),
        options={"temperature": 0.0},
    )
    return Intent.model_validate_json(response.get("message").get("content"))
