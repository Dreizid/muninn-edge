from typing import Literal

from muninn.spec import LocalDomainProvider, ToolResponse
from pydantic import BaseModel, Field

from .place import CountryInfo, place_service

geography_provider = LocalDomainProvider(
    domain="GEOGRAPHY",
    description=(
        "City and country facts: population, capital city, coordinates (latitude/longitude), "
        "timezone, continent, and ISO country code. "
        "Use for ANY question asking 'what is the population of...', 'what is the capital of...', "
        "'where is...', or 'what timezone is...'. "
        "Do NOT use for current clock time or weather."
    ),
)


class GetCityInfoArgs(BaseModel):
    """LLM tool call schema for getting city metadata."""

    query: str = Field(description='Exact city name only (e.g., "Paris", "Tokyo").')
    country_code: str | None = Field(
        default=None,
        description="Optional 2-letter ISO alpha-2 country code (e.g., 'JP', 'FR') to disambiguate identical city names.",
    )


def get_city_info_tool(call: GetCityInfoArgs) -> ToolResponse:
    """Thin adapter connecting the validated LLM schema to the core Python API."""
    output = place_service.resolve_city(
        query=call.query, country_code=call.country_code
    )
    if not output:
        return ToolResponse(
            success=False, error=f"The requested location: {call.query} was not found."
        )
    return ToolResponse(
        result=output.model_dump(), context_prompt=output.to_context_str(), success=True
    )


geography_provider.register(
    name="get_city_info",
    description=(
        "Gets location, coordinates, timezone, and population for a specific city. "
        "Do NOT use for countries or 'what is the capital of...' questions."
    ),
    arg_schema=GetCityInfoArgs,
    handler=get_city_info_tool,
)


class GetCountryInfoArgs(BaseModel):
    """LLM tool call schema for getting country metadata."""

    query: str = Field(description='Exact country name only (e.g., "Japan", "Brazil").')


def get_country_info_tool(call: GetCountryInfoArgs) -> ToolResponse:
    output = place_service.resolve_country(call.query)
    if not output:
        return ToolResponse(
            success=False, error=f"The requested location: {call.query} was not found."
        )
    return ToolResponse(
        result=output.model_dump(), context_prompt=output.to_context_str(), success=True
    )


geography_provider.register(
    name="get_country_info",
    description=(
        "Gets a country's capital city, continent, and ISO-2 code. "
        "Use for 'what is the capital of <country>?' or country-level facts."
    ),
    arg_schema=GetCountryInfoArgs,
    handler=get_country_info_tool,
)
