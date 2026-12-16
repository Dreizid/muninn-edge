from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from muninn.spec import ToolRequest

from butler.config import settings
from butler.tools.time import provider as time_provider_module
from butler.tools.time import time_provider
from butler.tools.time.time import get_current_time


async def test_time_provider_manifest() -> None:
    manifest = await time_provider.get_manifest()

    assert manifest.name == "time"
    assert [tool.name for tool in manifest.tools] == ["get_current_time"]


def test_get_current_time_returns_timezone_aware_datetime() -> None:
    now = get_current_time("Asia/Tokyo")

    assert isinstance(now, datetime)
    assert now.tzinfo == ZoneInfo("Asia/Tokyo")


async def test_get_current_time_local() -> None:
    response = await time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={})
    )

    assert response.success is True
    assert response.error is None
    assert response.result["location"] == settings.default_location
    assert response.result["timezone"] == settings.default_timezone
    assert isinstance(response.result["formatted_time"], str)
    assert response.context_prompt is not None
    assert response.context_prompt.startswith(f"Time in {settings.default_location}:")


async def test_get_current_time_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed_dt = datetime(2026, 12, 10, 8, 5, tzinfo=ZoneInfo("Asia/Tokyo"))
    monkeypatch.setattr(time_provider_module, "get_current_time", lambda tz: fixed_dt)

    response = await time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={"location": "Tokyo"})
    )

    assert response.success is True
    assert response.result == {
        "location": "Tokyo",
        "formatted_time": "8:05 AM",
        "date": "December 10, 2026",
        "day": "Thursday",
        "timezone": "Asia/Tokyo",
    }
    assert (
        response.context_prompt
        == "Time in Tokyo: 8:05 AM (Asia/Tokyo), Thursday, December 10, 2026."
    )


async def test_get_current_time_for_city() -> None:
    response = await time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={"location": "Tokyo"})
    )

    assert response.success is True
    assert response.result["location"] == "Tokyo"
    assert response.result["timezone"] == "Asia/Tokyo"
    assert response.context_prompt is not None
    assert response.context_prompt.startswith("Time in Tokyo:")


async def test_get_current_time_unknown_location_returns_error() -> None:
    response = await time_provider.execute(
        ToolRequest(
            tool_name="get_current_time", args={"location": "AtlantisNotARealCity"}
        )
    )

    assert response.success is False
    assert response.error is not None
    assert "AtlantisNotARealCity" in response.error


async def test_get_current_time_invalid_arg_type_returns_validation_error() -> None:
    response = await time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={"location": 12345})
    )

    assert response.success is False
    assert response.error is not None
