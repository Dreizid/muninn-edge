import asyncio

import pytest
from muninn.spec import ToolRequest
from ollama import AsyncClient

from butler.provider import ProviderManager
from butler.router import GENERAL_DOMAIN, intent_router
from butler.tool_selector import select_tools

pytestmark = pytest.mark.slm

NON_TOOL_DOMAINS = {GENERAL_DOMAIN}


async def _route_and_select(
    manager: ProviderManager,
    client: AsyncClient,
    prompt: str,
    chat_history: list[dict] | None = None,
    active_goal: str | None = None,
):
    """Mirror main.py's SLM routing -> tool-selection handoff without executing tools."""
    router_resp = await intent_router(
        chat_history or [], active_goal, prompt, manager.get_domains(), client=client
    )
    selected: list[tuple[str, ToolRequest]] = []
    unique_active_domains = list(
        dict.fromkeys(d for d in router_resp.domain if d not in NON_TOOL_DOMAINS)
    )
    tool_query = f"{prompt} (Intent: {router_resp.user_intent.replace('_', ' ')})"
    selections = await asyncio.gather(
        *(
            select_tools(
                tool_query, domain.upper(), manager.get_tools(domain), client=client
            )
            for domain in unique_active_domains
        )
    )
    for domain, (_rationale, requests) in zip(unique_active_domains, selections):
        selected.extend((domain, req) for req in requests)
    return router_resp, selected


@pytest.mark.parametrize(
    ("prompt", "expected_domain", "expected_tool", "expected_location"),
    [
        ("What time is it?", "time", "get_current_time", None),
        # ("Anong oras na sa Tokyo?", "time", "get_current_time", "Tokyo"),
        ("What is the weather right now?", "weather", "get_weather_by_location", None),
        (
            "How is the weather in Tagaytay?",
            "weather",
            "get_weather_by_location",
            "Tagaytay",
        ),
        # ("Kamusta ang panahon sa Cebu?", "weather", "get_weather_by_location", "Cebu"),
        # ("Umuulan ba ngayon?", "weather", "get_weather_by_location", None),
    ],
)
async def test_single_turn_pipeline(
    provider_manager: ProviderManager,
    ollama_client: AsyncClient,
    prompt: str,
    expected_domain: str,
    expected_tool: str,
    expected_location: str | None,
) -> None:
    router_resp, selected = await _route_and_select(
        provider_manager, ollama_client, prompt
    )

    assert expected_domain in router_resp.domain
    matching = [req for _domain, req in selected if req.tool_name == expected_tool]
    assert matching, f"Expected {expected_tool}, got {selected} (intent={router_resp})"
    location = matching[0].args.get("location")
    if expected_location is None:
        assert location in (None, "")
    else:
        assert location is not None
        assert expected_location.lower() in location.lower()


async def test_geography_pipeline(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    router_resp, selected = await _route_and_select(
        provider_manager, ollama_client, "What is the capital of Japan?"
    )

    assert "geography" in router_resp.domain
    assert any(
        req.tool_name == "get_country_info"
        and "japan" in (req.args.get("query") or "").lower()
        for _domain, req in selected
    )


async def test_followup_pronoun_resolves_location_for_tool_selector(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    history = [{"role": "user", "content": "What time is it in Manila?"}]
    router_resp, selected = await _route_and_select(
        provider_manager,
        ollama_client,
        prompt="How about the weather there?",
        chat_history=history,
        active_goal="get_time_in_manila",
    )

    assert "weather" in router_resp.domain
    assert "manila" in router_resp.user_intent.lower()
    assert any(
        req.tool_name == "get_weather_by_location"
        and req.args.get("location") is not None
        and "manila" in req.args["location"].lower()
        for _domain, req in selected
    )


async def test_conversation_prompt_selects_no_tools(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    # router_resp, selected = await _route_and_select(provider_manager, ollama_client, "Kamusta ka ngayon?")
    router_resp, selected = await _route_and_select(
        provider_manager, ollama_client, "Hey there, how are you doing?"
    )

    assert GENERAL_DOMAIN in router_resp.domain
    assert selected == []


async def test_pipeline_tool_request_executes_cleanly(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    router_resp, selected = await _route_and_select(
        provider_manager, ollama_client, "What is the capital of Japan?"
    )

    assert "geography" in router_resp.domain
    assert selected, f"Expected at least one selected tool, got none (intent={router_resp})"

    responses = await asyncio.gather(
        *(provider_manager.execute(domain, req) for domain, req in selected)
    )
    assert any(
        resp.success and resp.context_prompt and "Tokyo" in resp.context_prompt
        for resp in responses
    ), f"Expected successful geography response mentioning Tokyo, got {responses}"
