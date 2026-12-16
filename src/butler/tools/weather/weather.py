from typing import Any

import httpx
from butler.models.models import BaseToolOutput


class WeatherInfo(BaseToolOutput):
    """Snapshot of immediate weather conditions."""

    temp_c: float
    feels_like_c: float
    condition: str

    def to_context_str(self) -> str:
        """Format the weather snapshot into a concise string for the SLM context."""
        return f"{self.temp_c}°C (feels like {self.feels_like_c}°C), {self.condition}"


BASE_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = 5.0


async def get_current_weather(
    lat: float,
    lon: float,
    timezone: str = "auto",
    fields: tuple[str, ...] = (
        "temperature_2m",
        "apparent_temperature",
        "weather_code",
    ),
) -> WeatherInfo:
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": timezone,
        "current": ",".join(fields),
    }

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=TIMEOUT) as client:
        response = await client.get("", params=params)
        response.raise_for_status()

    current: dict[str, Any] = response.json()["current"]

    return WeatherInfo(
        temp_c=current["temperature_2m"],
        feels_like_c=current["apparent_temperature"],
        condition=_map_weather_code(current["weather_code"]),
    )


def _map_weather_code(code: int) -> str:
    """Translate WMO integer codes into human-readable descriptions."""
    if code == 0:
        return "Clear sky"
    if code in (1, 2, 3):
        return "Partly cloudy"
    if code in (45, 48):
        return "Foggy"
    if 51 <= code <= 67:
        return "Rain"
    if 80 <= code <= 82:
        return "Rain showers"
    if 95 <= code <= 99:
        return "Thunderstorm"
    return "Cloudy"
