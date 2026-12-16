import pytest
from muninn.spec import ToolRequest

from butler.tools.weather import provider as weather_provider_module
from butler.tools.weather import weather_provider
from butler.tools.weather.weather import WeatherInfo, _map_weather_code


async def test_weather_provider_manifest() -> None:
    manifest = await weather_provider.get_manifest()

    assert manifest.name == "weather"
    assert [tool.name for tool in manifest.tools] == ["get_weather_by_location"]


async def test_get_weather_by_location_city(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    async def fake_get_current_weather(
        lat: float, lon: float, timezone: str = "auto"
    ) -> WeatherInfo:
        captured.update({"lat": lat, "lon": lon, "timezone": timezone})
        return WeatherInfo(temp_c=22.5, feels_like_c=21.0, condition="Clear sky")

    monkeypatch.setattr(
        weather_provider_module, "get_current_weather", fake_get_current_weather
    )

    response = await weather_provider.execute(
        ToolRequest(tool_name="get_weather_by_location", args={"location": "Tokyo"})
    )

    assert response.success is True
    assert captured["timezone"] == "Asia/Tokyo"
    assert response.result["temp_c"] == 22.5
    assert response.result["feels_like_c"] == 21.0
    assert response.result["condition"] == "Clear sky"
    assert response.context_prompt == "22.5°C (feels like 21.0°C), Clear sky"


async def test_get_weather_by_location_defaults_to_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    async def fake_get_current_weather(
        lat: float, lon: float, timezone: str = "auto"
    ) -> WeatherInfo:
        nonlocal called
        called = True
        return WeatherInfo(temp_c=30.0, feels_like_c=33.0, condition="Partly cloudy")

    monkeypatch.setattr(
        weather_provider_module, "get_current_weather", fake_get_current_weather
    )

    response = await weather_provider.execute(
        ToolRequest(tool_name="get_weather_by_location", args={})
    )

    assert called is True
    assert response.success is True
    assert response.context_prompt == "30.0°C (feels like 33.0°C), Partly cloudy"


async def test_get_weather_by_location_unknown_city_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_if_called(*args, **kwargs):
        raise AssertionError("get_current_weather should not be called for unknown city")

    monkeypatch.setattr(weather_provider_module, "get_current_weather", fail_if_called)

    response = await weather_provider.execute(
        ToolRequest(
            tool_name="get_weather_by_location", args={"location": "NowhereCityXYZ"}
        )
    )

    assert response.success is False
    assert response.error == "Could not find location: NowhereCityXYZ"


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (0, "Clear sky"),
        (2, "Partly cloudy"),
        (45, "Foggy"),
        (61, "Rain"),
        (81, "Rain showers"),
        (95, "Thunderstorm"),
        (71, "Cloudy"),
    ],
)
def test_map_weather_code(code: int, expected: str) -> None:
    assert _map_weather_code(code) == expected


def test_weather_info_context_str() -> None:
    info = WeatherInfo(temp_c=27.4, feels_like_c=29.1, condition="Rain")
    assert info.to_context_str() == "27.4°C (feels like 29.1°C), Rain"
