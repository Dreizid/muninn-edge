import httpx
import pytest
from muninn.spec import LocalDomainProvider, ToolRequest, ToolResponse
from pydantic import BaseModel

from butler.provider import ProviderManager
from butler.tools.geography import geography_provider
from butler.tools.geography.place import place_service
from butler.tools.time import time_provider
from butler.tools.weather import provider as weather_provider_module
from butler.tools.weather import weather_provider
from butler.tools.weather.weather import WeatherInfo

pytestmark = pytest.mark.hard


class BoomArgs(BaseModel):
    value: str


def test_place_service_disambiguates_same_name_cities_by_country_code() -> None:
    paris_fr = place_service.resolve_city("Paris", country_code="FR")
    paris_us = place_service.resolve_city("Paris", country_code="US")

    assert paris_fr is not None
    assert paris_us is not None
    assert paris_fr.country_code == "FR"
    assert paris_us.country_code == "US"
    assert paris_fr.timezone == "Europe/Paris"
    assert paris_us.timezone == "America/Chicago"
    assert paris_fr.population > paris_us.population


def test_place_service_case_whitespace_and_ascii_normalization() -> None:
    tokyo = place_service.resolve_city("   tOkYo   ")
    sao_paulo = place_service.resolve_city("Sao Paulo")
    japan_iso = place_service.resolve_country("  jp ")
    ph_iso = place_service.resolve_country("PH")

    assert tokyo is not None and tokyo.name == "Tokyo"
    assert sao_paulo is not None and sao_paulo.name == "São Paulo"
    assert japan_iso is not None and japan_iso.name == "Japan"
    assert ph_iso is not None and ph_iso.capital == "Manila"


def test_place_service_resolve_falls_back_from_country_to_capital() -> None:
    resolved = place_service.resolve("South Korea")

    assert resolved is not None
    assert resolved.name == "Seoul"
    assert resolved.country_code == "KR"
    assert resolved.timezone == "Asia/Seoul"


def test_time_provider_resolves_country_name_to_capital_timezone() -> None:
    response = time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={"location": "South Korea"})
    )

    assert response.success is True
    assert response.result["location"] == "Seoul"
    assert response.result["timezone"] == "Asia/Seoul"


def test_geography_provider_disambiguates_london_canada() -> None:
    response = geography_provider.execute(
        ToolRequest(
            tool_name="get_city_info", args={"query": "London", "country_code": "CA"}
        )
    )

    assert response.success is True
    assert response.result["country_code"] == "CA"
    assert response.result["timezone"] == "America/Toronto"


def test_weather_provider_catches_http_failure_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_timeout(*args, **kwargs) -> WeatherInfo:
        raise httpx.ReadTimeout("Open-Meteo timed out")

    monkeypatch.setattr(weather_provider_module, "get_current_weather", raise_timeout)

    response = weather_provider.execute(
        ToolRequest(tool_name="get_weather_by_location", args={"location": "Tokyo"})
    )

    assert response.success is False
    assert response.error is not None
    assert "ReadTimeout" in response.error


def test_provider_manager_refresh_is_atomic_on_duplicate_domain_error() -> None:
    first = LocalDomainProvider(domain="ALPHA", description="First alpha")
    first.register(
        name="ok_tool",
        description="Always works",
        arg_schema=BoomArgs,
        handler=lambda call: ToolResponse(
            result={"value": call.value}, context_prompt=call.value, success=True
        ),
    )
    duplicate = LocalDomainProvider(domain="alpha", description="Duplicate alpha")
    duplicate.register(
        name="other_tool",
        description="Conflicts on domain",
        arg_schema=BoomArgs,
        handler=lambda call: ToolResponse(result={}, success=True),
    )

    manager = ProviderManager([first])
    assert [m.name for m in manager.get_domains()] == ["alpha"]

    with pytest.raises(ValueError, match="Duplicate domain"):
        manager.add_provider(duplicate, auto_refresh=True)

    # Prior working state must remain intact even after a failed refresh.
    assert [m.name for m in manager.get_domains()] == ["alpha"]
    resp = manager.execute("alpha", ToolRequest(tool_name="ok_tool", args={"value": "hi"}))
    assert resp.success is True
    assert resp.result == {"value": "hi"}


def test_provider_manager_isolates_handler_exceptions() -> None:
    faulty = LocalDomainProvider(domain="FAULTY", description="Faulty provider")

    def explode(call: BoomArgs) -> ToolResponse:
        raise RuntimeError(f"boom: {call.value}")

    faulty.register(
        name="explode",
        description="Raises RuntimeError",
        arg_schema=BoomArgs,
        handler=explode,
    )
    manager = ProviderManager([faulty])

    resp = manager.execute("FAULTY", ToolRequest(tool_name="explode", args={"value": "x"}))

    assert resp.success is False
    assert resp.error is not None
    assert "RuntimeError: boom: x" in resp.error
