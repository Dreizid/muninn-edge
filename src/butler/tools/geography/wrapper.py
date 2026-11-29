from typing import Literal

from pydantic import Field

from butler.models.enums import Domain
from butler.models.models import BaseToolCall
from butler.tools.registry import registry

from .place import CityInfo, CountryInfo, place_service

DEFAULT_DOMAIN = Domain.GEOGRAPHY


class GetCityInfoCall(BaseToolCall):
    """LLM tool call schema for getting city metadata."""

    tool_name: Literal["get_city_info"]
    query: str = Field(description='Exact city name only (e.g., "Paris", "Tokyo").')
    country_code: str | None = Field(
        default=None,
        description="Optional 2-letter ISO alpha-2 country code (e.g., 'JP', 'FR') to disambiguate identical city names.",
    )


@registry.register(
    domain=DEFAULT_DOMAIN,
    description=(
        "Gets location, coordinates, timezone, and population for a specific city. "
        "Do NOT use for countries or 'what is the capital of...' questions."
    ),
    call_schema=GetCityInfoCall,
)
def get_city_info_tool(call: GetCityInfoCall) -> CityInfo | None:
    """Thin adapter connecting the validated LLM schema to the core Python API."""
    return place_service.resolve_city(query=call.query, country_code=call.country_code)


class GetCountryInfoCall(BaseToolCall):
    """LLM tool call schema for getting country metadata."""

    tool_name: Literal["get_country_info"]
    query: str = Field(description='Exact country name only (e.g., "Japan", "Brazil").')


@registry.register(
    domain=DEFAULT_DOMAIN,
    description=(
        "Gets a country's capital city, continent, and ISO-2 code. "
        "Use for 'what is the capital of <country>?' or country-level facts."
    ),
    call_schema=GetCountryInfoCall,
)
def get_country_info_tool(call: GetCountryInfoCall) -> CountryInfo | None:
    return place_service.resolve_country(call.query)
