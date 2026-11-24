from typing import Literal

from pydantic import Field

from butler.models.enums import Domain
from butler.models.models import BaseToolCall
from butler.tools.registry import registry
from butler.tools.time.time import TimeInfo, get_current_time

DEFAULT_DOMAIN = Domain.TIME


class GetTimeCall(BaseToolCall):
    tool_name: Literal["get_current_time_tool"]
    location: str | None = Field(
        default=None,
        description="The city or country to check. Omit or leave empty ({}) if the user is asking about their own / local time.",
    )


@registry.register(
    domain=DEFAULT_DOMAIN,
    description="Gets the current time and date. Use this tool whenever the user asks for the time.",
    call_schema=GetTimeCall,
)
def get_current_time_tool(call: GetTimeCall) -> TimeInfo:
    return get_current_time(call.location)
