from typing import Literal

from pydantic import Field

from butler.models.enums import Domain
from butler.models.models import BaseToolCall
from butler.tools.geography.place import place_service
from butler.tools.registry import registry
from butler.tools.weather.weather import WeatherInfo, get_current_weather
from butler.config import settings

DEFAULT_DOMAIN = Domain.WEATHER


class GetWeatherCall(BaseToolCall):
    tool_name: Literal["get_current_weather"]
    location: str | None = Field(
        default=None,
        description="The city or municipality to check. Omit or leave null if the user is asking about their own / local weather.",
    )


@registry.register(
    domain=DEFAULT_DOMAIN,
    description=(
        "Gets the current weather. Use this tool whenever the user asks about "
        "the weather, temperature, or rain."
    ),
    call_schema=GetWeatherCall,
)
def get_current_weather_tool(call: GetWeatherCall) -> WeatherInfo | None:
    coords = place_service.resolve(call.location or settings.default_location)
    if not coords:
        return None
    info = get_current_weather(coords.latitude, coords.longitude, coords.timezone)
    return info
