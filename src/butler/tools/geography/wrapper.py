from typing import Literal

from pydantic import Field

from butler.models.enums import Domain
from butler.models.models import BaseToolCall
from butler.tools.registry import registry

from .place import CityInfo, CountryInfo, place_service

DEFAULT_DOMAIN = Domain.GEOGRAPHY


class ResolveCityCall(BaseToolCall):
    """LLM tool call schema for resolving city metadata."""

    tool_name: Literal["resolve_city"]
    query: str = Field(description='Exact city name only (e.g., "Paris", "Tokyo").')
    country_code: str | None = Field(
        default=None,
        description="Optional 2-letter ISO alpha-2 country code (e.g., 'JP', 'FR') to disambiguate identical city names.",
    )


@registry.register(
    domain=DEFAULT_DOMAIN,
    description="Gets coordinates, timezone, and population for a city.",
    call_schema=ResolveCityCall,
)
def resolve_city_tool(call: ResolveCityCall) -> CityInfo | None:
    """Thin adapter connecting the validated LLM schema to the core Python API."""
    return place_service.resolve_city(query=call.query, country_code=call.country_code)


class ResolveCountryCall(BaseToolCall):
    tool_name: Literal["resolve_country"]
    query: str = Field("")


@registry.register(
    domain=DEFAULT_DOMAIN,
    description="Gets capital city, continent, ISO-2 code, and primary timezone for a country.",
    call_schema=ResolveCountryCall,
)
def resolve_country_tool(call: ResolveCountryCall) -> CountryInfo | None:
    return place_service.resolve_country(call.query)
