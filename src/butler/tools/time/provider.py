from muninn.spec import LocalDomainProvider, ToolResponse
from pydantic import BaseModel, Field

from butler.config import settings
from butler.tools.geography.place import place_service
from butler.tools.time.time import get_current_time

DEFAULT_TIME_FORMAT = "%I:%M %p"

time_provider = LocalDomainProvider(
    domain="TIME",
    description="Select ONLY for checking the CURRENT clock time, today's date, or timezone conversions. DO NOT select for historical dates or birthdays.",
)


class GetTimeArgs(BaseModel):
    location: str | None = Field(
        default=None,
        description="The city or country to check. Omit or leave empty ({}) if the user is asking about their own / local time.",
    )


async def get_current_time_tool(call: GetTimeArgs) -> ToolResponse:
    location: str = settings.default_location
    timezone: str = settings.default_timezone

    if call.location:
        place = place_service.resolve(call.location)
        if not place:
            return ToolResponse(
                success=False, error=f"Could not resolve {call.location}"
            )
        location = place.name
        timezone = place.timezone

    now = get_current_time(timezone)
    formatted_time = now.strftime(DEFAULT_TIME_FORMAT).lstrip("0")
    date = now.strftime("%B %d, %Y")
    day = now.strftime("%A")

    return ToolResponse(
        result={
            "location": location,
            "formatted_time": formatted_time,
            "date": date,
            "day": day,
            "timezone": timezone,
        },
        context_prompt=(
            f"Time in {location}: {formatted_time} ({timezone}), {day}, {date}."
        ),
        success=True,
    )


time_provider.register(
    name="get_current_time",
    description="Gets the current time and date. Use this tool whenever the user asks for the time.",
    arg_schema=GetTimeArgs,
    handler=get_current_time_tool,
)
