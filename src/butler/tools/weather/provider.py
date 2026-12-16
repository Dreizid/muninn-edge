from muninn.spec import LocalDomainProvider, ToolResponse
from pydantic import BaseModel, Field

from butler.config import settings
from butler.tools.geography.place import place_service
from butler.tools.weather.weather import get_current_weather

weather_provider = LocalDomainProvider(
    domain="WEATHER",
    description="Select for checking current weather conditions, temperature, rain forecasts, or climate status for a specific city or area.",
)


class GetWeatherArgs(BaseModel):
    location: str | None = Field(
        default=None,
        description="The city or municipality to check. Omit or leave null if the user is asking about their own / local weather.",
    )


async def get_current_weather_tool(call: GetWeatherArgs) -> ToolResponse:
    coords = place_service.resolve(call.location or settings.default_location)
    if not coords:
        return ToolResponse(
            success=False, error=f"Could not find location: {call.location}"
        )
    info = await get_current_weather(coords.latitude, coords.longitude, coords.timezone)
    return ToolResponse(
        result=info.model_dump(), context_prompt=info.to_context_str(), success=True
    )


weather_provider.register(
    name="get_weather_by_location",
    description="Gets the current weather. Use this tool whenever the user asks about the weather, temperature, or rain.",
    arg_schema=GetWeatherArgs,
    handler=get_current_weather_tool,
)
