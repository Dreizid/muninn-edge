import zoneinfo
from datetime import datetime

from butler.models.models import BaseToolOutput
from butler.tools.geography.place import CityInfo, place_service

# TO DO: Extract this to a central config file
USER_TIMEZONE = "Asia/Manila"


class TimeInfo(BaseToolOutput):
    """
    Structured output for time queries.
    """

    location: str | None
    formatted_time: str
    date: str
    day: str
    timezone: str

    def to_context_str(self) -> str:
        """Render a concise sentence optimized for LLM context injection.

        Returns:
            A clean natural language string without unnecessary JSON tokens or syntax.
        """
        loc_display = self.location if self.location else "Local"
        return (
            f"Time in {loc_display}: {self.formatted_time} ({self.timezone}), "
            f"{self.day}, {self.date}."
        )


# TO DO: Remove transceding boundaries, should strictly get the time for the spercified location, any other tool calls and assumptions should be in the wrapper
def get_current_time(location: str | None = None) -> TimeInfo:
    """
    Gets the current time and date. Use this tool whenever the user asks for the time.
    Args:
        location: (optional) The city or country to check. Omit or leave empty ({}) if the user is asking about their own / local time.
    """
    timezone = USER_TIMEZONE
    place: CityInfo | None = None
    if location:
        place = place_service.resolve(location)
        if not place:
            raise ValueError(f"Could not resolve location: {location}")
        timezone = place.timezone
    tz = zoneinfo.ZoneInfo(timezone)
    now = datetime.now(tz)

    return TimeInfo(
        location=place.name if place else None,
        formatted_time=now.strftime("%-I: %M %p"),
        date=now.strftime("%B %d, %Y"),
        day=now.strftime("%A"),
        timezone=timezone,
    )
