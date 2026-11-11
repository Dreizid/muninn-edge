import ollama

from audio import tts
from models.models import (
    DomainEnum,
)
from tools.registry import AVAILABLE_TOOLS
from router import intent_router
from tool_selector import select_tools

# voice = tts.VoiceSynthesizer()


NON_TOOL_DOMAINS = {DomainEnum.GENERAL_KNOWLEDGE, DomainEnum.CONVERSATION}

messages = [
    {
        "role": "system",
        "content": "You are a personal assistant acting like a personal butler. The users queries will most likely be in taglish or mostly be in tagalog, since you are a lower end model convert the query into english first so that you dont struggle giving an output. If you do not have the capabilities or tools to answer a question, answer with I don't know, focus on short suggestions rather than a full guide unless user explictly asks for a guide.",
    }
]

active_goal: str | None = None

while True:
    prompt = input("\nPrompt: ").strip()
    if not prompt:
        continue

    router_resp = intent_router(messages, active_goal, prompt)
    print(f"[Router] {router_resp}")
    # if router_resp.is_new_topic:
    #     messages = [
    #         {
    #             "role": "system",
    #             "content": "You are a personal assistant acting like a personal butler. The users queries will most likely be in taglish or mostly be in tagalog, since you are a lower end model convert the query into english first so that you dont struggle giving an output. If you do not have the capabilities or tools to answer a question, answer with I don't know, focus on short suggestions rather than a full guide unless user explictly asks for a guide.",
    #         }
    #     ]
    active_goal = router_resp.user_intent

    messages.append({"role": "user", "content": prompt})

    # 3. Select tools across unique active domains
    tools = []
    unique_active_domains = {
        item for item in router_resp.domain if item not in NON_TOOL_DOMAINS
    }

    for domain in unique_active_domains:
        tool_selection = select_tools(prompt, domain.value.upper())
        if tool_selection and tool_selection.tools:
            print(f"[Tools Selected] {tool_selection.tools}")
            tools.extend(tool_selection.tools)

    # 4. Execute tools
    tool_messages = messages.copy()
    tool_outputs = []
    if tools:
        print("[Execution] Running tools...")
        for tool in tools:
            function_name = tool.tool_name
            if function_name in AVAILABLE_TOOLS:
                func = AVAILABLE_TOOLS[function_name]
                tool_output = func()
                if tool_output:
                    tool_outputs.append(tool_output)
                print(f"[Tool Output: {function_name}] {tool_output}")

    context_parts = []
    if active_goal:
        context_parts.append(f"Current topic focus: {active_goal.replace('_', ' ')}")
    if tool_outputs:
        context_parts.append(f"Current tool data: {', '.join(tool_outputs)}")

    if context_parts:
        guidance = " ".join(context_parts)
        tool_messages.append(
            {
                "role": "system",
                "content": (
                    f"[Directive]: {guidance} "
                    "Respond directly and naturally to the user as a butler. "
                    "Do NOT reference 'the context', 'active goal', or discuss format details."
                ),
            }
        )
    chat_resp = ollama.chat(model="qwen2.5:3b", messages=tool_messages)
    # 5. Generate reply
    assistant_reply = chat_resp["message"]["content"]
    print(assistant_reply)

    # CRITICAL: Record assistant reply so the LLM knows it already answered
    messages.append({"role": "assistant", "content": assistant_reply})
    # voice.speak(text=response["message"]["content"])
