import pytest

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
def test_select_time_tool(
    prompt: str, intent: str, expected_location: str | None
) -> None:
    selection = select_tools(_with_intent(prompt, intent), "TIME")

    assert len(selection.tools) == 1
    call = selection.tools[0]
    assert call.tool_name == "get_current_time_tool"
    if expected_location is None:
        assert call.location in (None, "")
    else:
        assert call.location is not None
        assert expected_location.lower() in call.location.lower()


@pytest.mark.parametrize(
    ("prompt", "intent", "expected_location"),
    [
        ("What is the weather right now?", "get_current_weather", None),
        # ("Umuulan ba ngayon?", "check_if_raining_now", None),
        ("How is the weather in Tagaytay?", "get_weather_in_tagaytay", "Tagaytay"),
        # ("Kamusta panahon sa Cebu?", "get_weather_in_cebu", "Cebu"),
    ],
)
def test_select_weather_tool(
    prompt: str, intent: str, expected_location: str | None
) -> None:
    selection = select_tools(_with_intent(prompt, intent), "WEATHER")

    assert len(selection.tools) == 1
    call = selection.tools[0]
    assert call.tool_name == "get_current_weather"
    if expected_location is None:
        assert call.location in (None, "")
    else:
        assert call.location is not None
        assert expected_location.lower() in call.location.lower()


@pytest.mark.parametrize(
    ("prompt", "intent", "expected_tool", "expected_query"),
    [
        ("What is the population of Paris?", "get_population_of_paris", "get_city_info", "Paris"),
        ("Where is Tokyo located?", "locate_tokyo", "get_city_info", "Tokyo"),
        ("What is the capital of Japan?", "get_capital_of_japan", "get_country_info", "Japan"),
        # ("Ano ang capital ng Philippines?", "get_capital_of_philippines", "get_country_info", "Philippines"),
    ],
)
def test_select_geography_tool(
    prompt: str, intent: str, expected_tool: str, expected_query: str
) -> None:
    selection = select_tools(_with_intent(prompt, intent), "GEOGRAPHY")

    assert len(selection.tools) >= 1
    matching = [call for call in selection.tools if call.tool_name == expected_tool]
    assert matching, f"Expected {expected_tool}, got {selection.tools}"
    assert expected_query.lower() in matching[0].query.lower()


@pytest.mark.parametrize(
    ("query", "domain"),
    [
        ("Tell me a joke. (Intent: tell a joke)", "TIME"),
        ("What is the weather in Manila? (Intent: get weather in manila)", "TIME"),
        ("What time is it? (Intent: get current time)", "WEATHER"),
        ("Hello, good morning! (Intent: greet user)", "GEOGRAPHY"),
    ],
)
def test_out_of_domain_query_returns_no_tools(query: str, domain: str) -> None:
    selection = select_tools(query, domain)

    assert selection.tools == []


def test_unpopulated_domain_returns_empty_list() -> None:
    assert select_tools("Check docker containers (Intent: check docker)", "HOMELAB") == []
