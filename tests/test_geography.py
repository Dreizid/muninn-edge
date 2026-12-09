from muninn.spec import ToolRequest

from butler.tools.geography import geography_provider


def test_geography_provider_manifest() -> None:
    manifest = geography_provider.get_manifest()

    assert manifest.name == "geography"
    assert {tool.name for tool in manifest.tools} == {
        "get_city_info",
        "get_country_info",
    }


def test_get_city_info_success() -> None:
    response = geography_provider.execute(
        ToolRequest(
            tool_name="get_city_info", args={"query": "Paris", "country_code": "FR"}
        )
    )

    assert response.success is True
    assert response.result["name"] == "Paris"
    assert response.result["country_code"] == "FR"
    assert response.context_prompt is not None
    assert "City: Paris (FR)" in response.context_prompt


def test_get_city_info_not_found() -> None:
    response = geography_provider.execute(
        ToolRequest(tool_name="get_city_info", args={"query": "NonexistentCityXYZ"})
    )

    assert response.success is False
    assert response.error is not None
    assert "NonexistentCityXYZ" in response.error


def test_get_city_info_missing_required_arg() -> None:
    response = geography_provider.execute(
        ToolRequest(tool_name="get_city_info", args={})
    )

    assert response.success is False
    assert response.error is not None


def test_get_country_info_success() -> None:
    response = geography_provider.execute(
        ToolRequest(tool_name="get_country_info", args={"query": "Japan"})
    )

    assert response.success is True
    assert response.result["iso2"] == "JP"
    assert response.result["name"] == "Japan"
    assert response.result["capital"] == "Tokyo"
    assert response.context_prompt is not None
    assert "Country: Japan (JP)" in response.context_prompt
    assert "Capital: Tokyo" in response.context_prompt


def test_get_country_info_not_found() -> None:
    response = geography_provider.execute(
        ToolRequest(tool_name="get_country_info", args={"query": "Atlantis"})
    )

    assert response.success is False
    assert response.error is not None
    assert "Atlantis" in response.error
