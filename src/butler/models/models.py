from abc import ABC, abstractmethod
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field
from typing import Any
from butler.models.enums import Domain, ToolEnum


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

    domain: list[Domain] = Field(
        min_length=1,
        max_length=2,
        description=f"Map to the correct domain.",
    )


class ToolCallRequest(BaseModel):
    rationale: str = Field(
        description="Why is this specific tool required and why you chose it."
    )
    tool_name: ToolEnum = Field(description="Name of the function to execute.")
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Key-value arguments extracted from the user query",
    )


class ToolDecision(BaseModel):
    """Classifies the correct tool to use for the user's request."""

    tools: list[ToolCallRequest] = Field(
        description="List of tools to help with the user's request."
    )


class BaseToolOutput(BaseModel, ABC):
    """
    Abstract contract for all structured tool execution outputs.

    Enforces consistent error tracking across the runtime while requiring every
    subclass to define a clean, token-efficient context serializer for LLM injection.
    """

    success: bool = Field(
        default=True,
        description="Indicates whether the tool executed cleanly without runtime errors.",
    )

    @abstractmethod
    def to_context_str(self) -> str:
        """Render a concise natural language summary for LLM prompt injection.

        Subclasses must implement this to prevent raw JSON or dict syntax from
        leaking into the small language model's context window.

        Returns:
            A declarative sentence summarizing the tool's findings.
        """

    def __str__(self) -> str:
        """Delegate default string conversion directly to the LLM context format."""
        return self.to_context_str()


class BaseToolCall(BaseModel):
    rationale: str = Field(
        description="Brief explanation of why these arguments were extracted from the query."
    )

    def to_kwargs(self) -> dict:
        return self.model_dump(exclude={"rationale", "tool_name"}, exclude_none=True)


class ToolSelection(BaseModel):
    rationale: str
    tools: list[BaseToolCall]
