import ollama
from muninn.spec import ToolResponse

from butler.provider import ProviderManager
from butler.router import GENERAL_DOMAIN, intent_router
from butler.tool_selector import select_tools
from butler.tools.time import time_provider
from butler.tools.weather import weather_provider
from butler.tools.geography import geography_provider

# voice = tts.VoiceSynthesizer()

manager = ProviderManager([time_provider, weather_provider, geography_provider])

NON_TOOL_DOMAINS = {GENERAL_DOMAIN}

messages = [
    {
        "role": "system",
        "content": "You are a personal assistant acting like a personal butler. The users queries will most likely be in taglish or mostly be in tagalog, since you are a lower end model convert the query into english first so that you dont struggle giving an output. If you do not have the capabilities or tools to answer a question, answer with I don't know, focus on short suggestions rather than a full guide unless user explictly asks for a guide.",
    }
]


def main():
    active_goal: str | None = None
    while True:
        prompt = input("\nPrompt: ").strip()
        if not prompt:
            continue

        router_resp = intent_router(
            messages, active_goal, prompt, manager.get_domains()
        )
        print(f"[Router] {router_resp}")
        active_goal = router_resp.user_intent

        messages.append({"role": "user", "content": prompt})

        # 3. Select tools across unique active domains
        results: list[ToolResponse] = []
        unique_active_domains = list(
            dict.fromkeys(
                item for item in router_resp.domain if item not in NON_TOOL_DOMAINS
            )
        )

        for domain in unique_active_domains:
            tool_query = (
                f"{prompt} (Intent: {router_resp.user_intent.replace('_', ' ')})"
            )
            rationale, requests = select_tools(
                tool_query, domain.upper(), manager.get_tools(domain)
            )
            if requests:
                print(f"[Tool Selector Result]: {requests} \nRationale: {rationale}")
                print("[Execution] Running tools...")
                for request in requests:
                    results.append(manager.execute(domain, request))

        print(f"[Tool Output]: {results}")

        tool_messages = messages.copy()
        context_parts = []
        if active_goal:
            context_parts.append(
                f"Current topic focus: {active_goal.replace('_', ' ')}"
            )
        if results:
            context_results = []
            for result in results:
                if not result.success:
                    err = result.error or "Unknown tool error"
                    print(f"Failed executing tool. Error: {err}")
                    context_results.append(err)
                elif result.context_prompt:
                    context_results.append(result.context_prompt)
            context_parts.append(f"Current tool data: {', '.join(context_results)}")
        elif unique_active_domains:
            tool_messages.append(
                {
                    "role": "system",
                    "content": (
                        "The tool didn't return any results. DO NOT make up random facts. Just answer with I dont know."
                    ),
                }
            )

        if context_parts:
            guidance = " ".join(context_parts)
            tool_messages.append(
                {
                    "role": "system",
                    "content": (
                        f"[Directive]: {guidance} "
                        "Respond directly and naturally to the user as a butler. "
                        "Do NOT reference 'the context', 'active goal', or discuss format details."
                        "Do NOT volunteer extra details (like the date, day of week, or IANA timezone) unless the user explicitly asked for them. "
                        "If the tool produced an error DO NOT make up the answer."
                        "If the message has Current tool data, ignore any conflicting figures from earlier assistant turns"
                    ),
                }
            )
        chat_resp = ollama.chat(model="qwen2.5:3b-instruct", messages=tool_messages)
        # 5. Generate reply
        assistant_reply = chat_resp["message"]["content"]
        print(assistant_reply)

        # CRITICAL: Record assistant reply so the LLM knows it already answered
        messages.append({"role": "assistant", "content": assistant_reply})
        # voice.speak(text=response["message"]["content"])


if __name__ == "__main__":
    main()
