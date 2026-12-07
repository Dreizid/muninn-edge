from muninn.spec import ToolRequest

from butler.tools.time import time_provider
from butler.tools.time.time import USER_TIMEZONE


def test_time_provider_manifest() -> None:
    manifest = time_provider.get_manifest()

    assert manifest.name == "time"
    assert [tool.name for tool in manifest.tools] == ["get_current_time"]


def test_get_current_time_local() -> None:
    response = time_provider.execute(ToolRequest(tool_name="get_current_time", args={}))

    assert response.success is True
    assert response.error is None
    assert response.result["location"] is None
    assert response.result["timezone"] == USER_TIMEZONE
    assert response.context_prompt is not None
    assert response.context_prompt.startswith("Time in Local:")


def test_get_current_time_for_city() -> None:
    response = time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={"location": "Tokyo"})
    )

    assert response.success is True
    assert response.result["location"] == "Tokyo"
    assert response.result["timezone"] == "Asia/Tokyo"
    assert response.context_prompt is not None
    assert response.context_prompt.startswith("Time in Tokyo:")


def test_get_current_time_unknown_location_returns_error() -> None:
    response = time_provider.execute(
        ToolRequest(
            tool_name="get_current_time", args={"location": "AtlantisNotARealCity"}
        )
    )

    assert response.success is False
    assert response.error is not None
    assert "AtlantisNotARealCity" in response.error


def test_get_current_time_invalid_arg_type_returns_validation_error() -> None:
    response = time_provider.execute(
        ToolRequest(tool_name="get_current_time", args={"location": 12345})
    )

    assert response.success is False
    assert response.error is not None
