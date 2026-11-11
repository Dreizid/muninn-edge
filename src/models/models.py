from enum import StrEnum

from pydantic import BaseModel, Field

from tools.registry import TOOL_REGISTRY, AVAILABLE_TOOLS, domain_descriptions

DomainEnum = StrEnum("DomainEnum", list(TOOL_REGISTRY.keys()))
ToolEnum = StrEnum("ToolEnum", list(AVAILABLE_TOOLS.keys()))


class Intent(BaseModel):
    """Classifies the user's intent to determine if a tool is needed."""

    rationale: str = Field(
        description="State what action or knowledge is needed and explicitly name which domain(s) handle it and why (e.g., 'User wants travel spots, which requires GENERAL_KNOWLEDGE, not a clock or weather tool')."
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

    domain: list[DomainEnum] = Field(
        min_length=1,
        max_length=2,
        description=f"Map to the correct domain. RULES: {domain_descriptions}",
    )


class ToolCallRequest(BaseModel):
    rationale: str = Field(
        description="Why is this specific tool required and why you chose it."
    )
    tool_name: ToolEnum = Field(description="Name of the function to execute.")


class ToolDecision(BaseModel):
    """Classifies the correct tool to use for the user's request."""

    tools: list[ToolCallRequest] = Field(
        description="List of tools to help with the user's request."
    )


