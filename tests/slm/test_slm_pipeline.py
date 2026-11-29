import pytest

from butler.models.enums import Domain
from butler.router import intent_router
from butler.tool_selector import select_tools

pytestmark = pytest.mark.slm

NON_TOOL_DOMAINS = {Domain.GENERAL_KNOWLEDGE, Domain.CONVERSATION}


def _route_and_select(
    prompt: str,
    chat_history: list[dict] | None = None,
    active_goal: str | None = None,
):
    """Mirror main.py's SLM routing -> tool-selection handoff without executing tools."""
    router_resp = intent_router(chat_history or [], active_goal, prompt)
    selected = []
    for domain in {d for d in router_resp.domain if d not in NON_TOOL_DOMAINS}:
        tool_query = f"{prompt} (Intent: {router_resp.user_intent.replace('_', ' ')})"
        result = select_tools(tool_query, domain.value.upper())
        if result:
            selected.extend(result.tools)
    return router_resp, selected


@pytest.mark.parametrize(
    ("prompt", "expected_domain", "expected_tool", "expected_location"),
    [
        ("What time is it?", Domain.TIME, "get_current_time_tool", None),
        # ("Anong oras na sa Tokyo?", Domain.TIME, "get_current_time_tool", "Tokyo"),
        ("What is the weather right now?", Domain.WEATHER, "get_current_weather", None),
        ("How is the weather in Tagaytay?", Domain.WEATHER, "get_current_weather", "Tagaytay"),
        # ("Kamusta ang panahon sa Cebu?", Domain.WEATHER, "get_current_weather", "Cebu"),
        # ("Umuulan ba ngayon?", Domain.WEATHER, "get_current_weather", None),
    ],
)
def test_single_turn_pipeline(
    prompt: str,
    expected_domain: Domain,
    expected_tool: str,
    expected_location: str | None,
) -> None:
    router_resp, selected = _route_and_select(prompt)

    assert expected_domain in router_resp.domain
    matching = [call for call in selected if call.tool_name == expected_tool]
    assert matching, f"Expected {expected_tool}, got {selected} (intent={router_resp})"
    if expected_location is None:
        assert matching[0].location in (None, "")
    else:
        assert matching[0].location is not None
        assert expected_location.lower() in matching[0].location.lower()


def test_geography_pipeline() -> None:
    router_resp, selected = _route_and_select("What is the capital of Japan?")

    assert Domain.GEOGRAPHY in router_resp.domain
    assert any(
        call.tool_name == "get_country_info" and "japan" in call.query.lower()
        for call in selected
    )


def test_followup_pronoun_resolves_location_for_tool_selector() -> None:
    history = [{"role": "user", "content": "What time is it in Manila?"}]
    router_resp, selected = _route_and_select(
        prompt="How about the weather there?",
        chat_history=history,
        active_goal="get_time_in_manila",
    )

    assert Domain.WEATHER in router_resp.domain
    assert "manila" in router_resp.user_intent.lower()
    assert any(
        call.tool_name == "get_current_weather"
        and call.location is not None
        and "manila" in call.location.lower()
        for call in selected
    )


def test_conversation_prompt_selects_no_tools() -> None:
    # router_resp, selected = _route_and_select("Kamusta ka ngayon?")
    router_resp, selected = _route_and_select("Hey there, how are you doing?")

    assert Domain.CONVERSATION in router_resp.domain
    assert selected == []
