from typing import Annotated, Any, Callable, Union, get_args

from pydantic import BaseModel, Field, create_model

from butler.models.enums import Domain
from butler.models.models import BaseToolCall

TOOL_REGISTRY = {
    # -------------------------------------------------------------
    # Positive Non-Tool Sinks (Replacing the vague NO_TOOL vacuum)
    # -------------------------------------------------------------
    # "GENERAL_KNOWLEDGE": {
    #     "description": "Select for factual answers, travel destinations, food/recipes, recommendations, history, science, advice, or general how-tos.",
    #     "tools": [],  # Handled natively by the LLM
    # },
    "CONVERSATION": {
        "description": "Select for casual chit-chat, greetings, personal opinions, philosophy, jokes, or emotional check-ins.",
        "tools": [],  # Handled natively by the LLM
    },
    # -------------------------------------------------------------
    # Active Tool Domains (Mocked with empty lists for now)
    # -------------------------------------------------------------
    "GEOGRAPHY": {
        "description": (
            "City and country facts: population, capital city, coordinates (latitude/longitude), "
            "timezone, continent, and ISO country code. "
            "Use for ANY question asking 'what is the population of...', 'what is the capital of...', "
            "'where is...', or 'what timezone is...'. "
            "Do NOT use for current clock time or weather."
        ),
        "tools": [],
    },
    "TIME": {
        "description": "Select ONLY for checking the CURRENT clock time, today's date, or timezone conversions. DO NOT select for historical dates or birthdays.",
        "tools": [],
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


class RegisteredTool(BaseModel):
    """Stores a tool function alongside its explicit Pydantic call schema."""

    name: str
    domain: str  # Maybe an enum here would be better
    description: str
    call_schema: type[BaseToolCall]
    func: Callable[..., Any]

    def to_prompt_spec(self) -> str:
        """Render a concise, LLM-friendly specification of this tool and its arguments."""
        arg_lines: list[str] = []

        for field_name, field_info in self.call_schema.model_fields.items():
            # Skip the discriminator tag since the tool header already states the name
            if field_name == "tool_name":
                continue

            # Extract readable type name (fallback to str(annotation) for unions like `str | None`)
            annotation = field_info.annotation
            type_name = getattr(annotation, "__name__", str(annotation))

            req_label = "required" if field_info.is_required() else "optional"
            desc = field_info.description or "No description provided."

            arg_lines.append(f"  - {field_name} ({type_name}, {req_label}): {desc}")

        args_block = "\n".join(arg_lines) if arg_lines else "  - (no arguments)"

        return (
            f"Tool: {self.name}\n"
            f"Description: {self.description}\n"
            f"Arguments:\n{args_block}"
        )


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, RegisteredTool] = {}
        self._selection_models: dict[str, type[BaseModel]] = {}

    def register(
        self, domain: str, description: str, call_schema: type[BaseToolCall]
    ) -> Callable:
        tool_field = call_schema.model_fields.get("tool_name")
        if tool_field is None or not get_args(tool_field.annotation):
            raise ValueError(
                f"{call_schema.__name__} must declare `tool_name: Literal['...']`"
            )
        tool_name: str = get_args(tool_field.annotation)[0]

        def decorator(func: Callable) -> Callable:
            self._tools[tool_name] = RegisteredTool(
                name=tool_name,
                domain=domain.upper(),
                description=description,
                call_schema=call_schema,
                func=func,
            )
            return func

        return decorator

    def get_by_domain(self, domain: str) -> list[RegisteredTool]:
        return [t for t in self._tools.values() if t.domain == domain.upper()]

    def execute(self, call: type[BaseToolCall]) -> Any:
        tool = self._tools[call.tool_name]
        return tool.func(call)

    def build_selection_model(self, domain: str) -> type[BaseModel]:
        if domain in self._selection_models:
            return self._selection_models[domain]

        domain_tools = self.get_by_domain(domain)
        if not domain_tools:
            raise ValueError(f"No tools registered for domain: {domain}")

        schemas = tuple(tool.call_schema for tool in domain_tools)

        if len(schemas) == 1:
            call_type = schemas[0]
        else:
            call_type = Annotated[Union[schemas], Field(discriminator="tool_name")]

        model = create_model(
            f"{domain}Selection",
            rationale=(str, ...),
            tools=(list[call_type], ...),  # type: ignore[valid-type]
        )
        self._selection_models[domain] = model
        return model


registry = ToolRegistry()
