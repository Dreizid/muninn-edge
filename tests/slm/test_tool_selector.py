import pytest
from muninn.spec import ToolRequest
from ollama import AsyncClient

from butler.provider import ProviderManager
from butler.tool_selector import select_tools

pytestmark = pytest.mark.slm


def _with_intent(prompt: str, intent: str) -> str:
    """Mirror main.py's tool_query formatting."""
    return f"{prompt} (Intent: {intent.replace('_', ' ')})"


@pytest.mark.parametrize(
    ("prompt", "intent", "expected_location"),
    [
        ("What time is it?", "get_current_time", None),
        # ("Anong oras na ngayon?", "get_current_time", None),
        ("What time is it in Tokyo?", "get_time_in_tokyo", "Tokyo"),
        # ("Anong oras na sa Manila?", "get_time_in_manila", "Manila"),
    ],
)
async def test_select_time_tool(
    provider_manager: ProviderManager,
    ollama_client: AsyncClient,
    prompt: str,
    intent: str,
    expected_location: str | None,
) -> None:
    rationale, requests = await select_tools(
        _with_intent(prompt, intent),
        "TIME",
        provider_manager.get_tools("time"),
        client=ollama_client,
    )

    assert rationale.strip()
    assert len(requests) == 1
    call = requests[0]
    assert isinstance(call, ToolRequest)
    assert call.tool_name == "get_current_time"
    location = call.args.get("location")
    if expected_location is None:
        assert location in (None, "")
    else:
        assert location is not None
        assert expected_location.lower() in location.lower()


@pytest.mark.parametrize(
    ("prompt", "intent", "expected_location"),
    [
        ("What is the weather right now?", "get_current_weather", None),
        # ("Umuulan ba ngayon?", "check_if_raining_now", None),
        ("How is the weather in Tagaytay?", "get_weather_in_tagaytay", "Tagaytay"),
        # ("Kamusta panahon sa Cebu?", "get_weather_in_cebu", "Cebu"),
    ],
)
async def test_select_weather_tool(
    provider_manager: ProviderManager,
    ollama_client: AsyncClient,
    prompt: str,
    intent: str,
    expected_location: str | None,
) -> None:
    rationale, requests = await select_tools(
        _with_intent(prompt, intent),
        "WEATHER",
        provider_manager.get_tools("weather"),
        client=ollama_client,
    )

    assert rationale.strip()
    assert len(requests) == 1
    call = requests[0]
    assert isinstance(call, ToolRequest)
    assert call.tool_name == "get_weather_by_location"
    location = call.args.get("location")
    if expected_location is None:
        assert location in (None, "")
    else:
        assert location is not None
        assert expected_location.lower() in location.lower()


@pytest.mark.parametrize(
    ("prompt", "intent", "expected_tool", "expected_query"),
    [
        (
            "What is the population of Paris?",
            "get_population_of_paris",
            "get_city_info",
            "Paris",
        ),
        ("Where is Tokyo located?", "locate_tokyo", "get_city_info", "Tokyo"),
        (
            "What is the capital of Japan?",
            "get_capital_of_japan",
            "get_country_info",
            "Japan",
        ),
        # ("Ano ang capital ng Philippines?", "get_capital_of_philippines", "get_country_info", "Philippines"),
    ],
)
async def test_select_geography_tool(
    provider_manager: ProviderManager,
    ollama_client: AsyncClient,
    prompt: str,
    intent: str,
    expected_tool: str,
    expected_query: str,
) -> None:
    rationale, requests = await select_tools(
        _with_intent(prompt, intent),
        "GEOGRAPHY",
        provider_manager.get_tools("geography"),
        client=ollama_client,
    )

    assert rationale.strip()
    assert len(requests) >= 1
    matching = [call for call in requests if call.tool_name == expected_tool]
    assert matching, f"Expected {expected_tool}, got {requests}"
    query = matching[0].args.get("query")
    assert query is not None
    assert expected_query.lower() in query.lower()


@pytest.mark.parametrize(
    ("query", "domain"),
    [
        ("Tell me a joke. (Intent: tell a joke)", "time"),
        ("What is the weather in Manila? (Intent: get weather in manila)", "time"),
        ("What time is it? (Intent: get current time)", "weather"),
        ("Hello, good morning! (Intent: greet user)", "geography"),
    ],
)
async def test_out_of_domain_query_returns_no_tools(
    provider_manager: ProviderManager,
    ollama_client: AsyncClient,
    query: str,
    domain: str,
) -> None:
    _rationale, requests = await select_tools(
        query,
        domain.upper(),
        provider_manager.get_tools(domain),
        client=ollama_client,
    )

    assert requests == []


async def test_unpopulated_domain_returns_empty_list(
    ollama_client: AsyncClient,
) -> None:
    rationale, requests = await select_tools(
        "Check docker containers (Intent: check docker)",
        "HOMELAB",
        [],
        client=ollama_client,
    )

    assert rationale == "No tools to select from."
    assert requests == []
