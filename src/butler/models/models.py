from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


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
