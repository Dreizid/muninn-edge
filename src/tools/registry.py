from tools.time import get_current_time

TOOL_REGISTRY = {
    # -------------------------------------------------------------
    # Positive Non-Tool Sinks (Replacing the vague NO_TOOL vacuum)
    # -------------------------------------------------------------
    "GENERAL_KNOWLEDGE": {
        "description": "Select for factual answers, travel destinations, food/recipes, recommendations, history, science, advice, or general how-tos.",
        "tools": [],  # Handled natively by the LLM
    },
    "CONVERSATION": {
        "description": "Select for casual chit-chat, greetings, personal opinions, philosophy, jokes, or emotional check-ins.",
        "tools": [],  # Handled natively by the LLM
    },
    # -------------------------------------------------------------
    # Active Tool Domains (Mocked with empty lists for now)
    # -------------------------------------------------------------
    "TIME": {
        "description": "Select ONLY for checking the CURRENT clock time, today's date, or timezone conversions. DO NOT select for historical dates or birthdays.",
        "tools": [get_current_time],
    },
    "WEATHER": {
        "description": "Select for checking current weather conditions, temperature, rain forecasts, or climate status for a specific city or area.",
        "tools": [],  # Mocked
    },
    "NOTES_AND_TASKS": {
        "description": "Select for creating, searching, appending, or managing user notes, Obsidian vault entries, reminders, to-do lists, and logs.",
        "tools": [],  # Mocked
    },
    "MEDIA_CONTROL": {
        "description": "Select for playing, pausing, skipping music or podcasts, controlling Spotify, or adjusting audio volume.",
        "tools": [],  # Mocked
    },
    "HOMELAB": {
        "description": "Select for inspecting server health, Docker container statuses, network tunnels, mini-PC reboots, or homelab commands.",
        "tools": [],  # Mocked
    },
}

AVAILABLE_TOOLS = {
    func.__name__: func for domain in TOOL_REGISTRY.values() for func in domain["tools"]
}


domain_descriptions = " | ".join(
    [f"{d}: {data['description']}" for d, data in TOOL_REGISTRY.items()]
)
