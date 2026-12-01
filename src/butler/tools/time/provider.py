from muninn.spec import LocalDomainProvider, ToolResponse
from pydantic import BaseModel, Field

from butler.models.enums import Domain
from butler.tools.time.time import get_current_time

DEFAULT_DOMAIN = Domain.TIME

time_provider = LocalDomainProvider(
    domain="TIME",
    description="Select ONLY for checking the CURRENT clock time, today's date, or timezone conversions. DO NOT select for historical dates or birthdays.",
)


class GetTimeArgs(BaseModel):
    location: str | None = Field(
        default=None,
        description="The city or country to check. Omit or leave empty ({}) if the user is asking about their own / local time.",
    )


def get_current_time_tool(call: GetTimeArgs) -> ToolResponse:
    # TO DO: Update this to reflect the future change in get_current_time function
    output = get_current_time(call.location)
    return ToolResponse(
        result=output.model_dump(), context_prompt=output.to_context_str(), success=True
    )


time_provider.register(
    name="get_current_time",
    description="Gets the current time and date. Use this tool whenever the user asks for the time.",
    arg_schema=GetTimeArgs,
    handler=get_current_time_tool,
)
