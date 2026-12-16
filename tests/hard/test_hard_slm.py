import asyncio

import pytest
from muninn.spec import DomainManifest, ToolRequest
from ollama import AsyncClient

from butler.provider import ProviderManager
from butler.router import GENERAL_DOMAIN, Intent, intent_router
from butler.tool_selector import select_tools
from butler.tools.geography.place import place_service

pytestmark = [pytest.mark.slm, pytest.mark.hard]

NON_TOOL_DOMAINS = {GENERAL_DOMAIN}


def _with_intent(prompt: str, intent: str) -> str:
    return f"{prompt} (Intent: {intent.replace('_', ' ')})"


async def _route_and_select(
    manager: ProviderManager,
    client: AsyncClient,
    prompt: str,
    chat_history: list[dict] | None = None,
    active_goal: str | None = None,
):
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


# ---------------------------------------------------------------------------
# Hard Router Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt", "forbidden_domain"),
    [
        # Historical dates / birthdays explicitly excluded by time_provider
        pytest.param(
            "When was Albert Einstein born?",
            "time",
            marks=pytest.mark.xfail(
                strict=False,
                reason="qwen2.5:3b-instruct routes historical dates to 'time' without a dedicated general_knowledge domain",
            ),
        ),
        pytest.param(
            "What year did World War II end?",
            "time",
            marks=pytest.mark.xfail(
                strict=False,
                reason="qwen2.5:3b-instruct routes historical dates to 'time' without a dedicated general_knowledge domain",
            ),
        ),
        # Idioms / figurative mentions of weather and time
        ("I feel a bit under the weather today, any advice?", "weather"),
        ("Do you think I have enough time in life to learn piano?", "time"),
    ],
)
async def test_router_avoids_domain_traps(
    domains: list[DomainManifest],
    ollama_client: AsyncClient,
    prompt: str,
    forbidden_domain: str,
) -> None:
    result = await intent_router(
        chat_history=[],
        active_goal=None,
        current_prompt=prompt,
        domains=domains,
        client=ollama_client,
    )

    assert isinstance(result, Intent)
    assert forbidden_domain not in result.domain
    assert GENERAL_DOMAIN in result.domain


async def test_router_multi_turn_pronoun_tracks_latest_entity_not_first(
    domains: list[DomainManifest], ollama_client: AsyncClient
) -> None:
    history = [
        {"role": "user", "content": "What time is it in Tokyo?"},
        {"role": "user", "content": "How about in Paris?"},
    ]
    result = await intent_router(
        chat_history=history,
        active_goal="get_time_in_paris",
        current_prompt="And is it raining there?",
        domains=domains,
        client=ollama_client,
    )

    assert "weather" in result.domain
    assert "paris" in result.user_intent.lower()
    assert "tokyo" not in result.user_intent.lower()


@pytest.mark.xfail(
    strict=False,
    reason="qwen2.5:3b-instruct sets is_new_topic=True on country-swap follow-ups despite resolving domain and intent correctly",
)
async def test_router_implicit_continuation_swaps_country(
    domains: list[DomainManifest], ollama_client: AsyncClient
) -> None:
    history = [{"role": "user", "content": "What is the capital of Brazil?"}]
    result = await intent_router(
        chat_history=history,
        active_goal="get_capital_of_brazil",
        current_prompt="What about Canada?",
        domains=domains,
        client=ollama_client,
    )

    assert result.is_new_topic is False
    assert "geography" in result.domain
    assert "canada" in result.user_intent.lower()


async def test_router_abandons_tool_thread_for_chitchat(
    domains: list[DomainManifest], ollama_client: AsyncClient
) -> None:
    history = [{"role": "user", "content": "What's the weather in Manila?"}]
    result = await intent_router(
        chat_history=history,
        active_goal="get_weather_in_manila",
        current_prompt="Actually never mind, tell me a short joke.",
        domains=domains,
        client=ollama_client,
    )

    assert result.is_new_topic is True
    assert GENERAL_DOMAIN in result.domain
    assert "weather" not in result.domain


async def test_router_triple_domain_query(
    domains: list[DomainManifest], ollama_client: AsyncClient
) -> None:
    result = await intent_router(
        chat_history=[],
        active_goal=None,
        current_prompt="Tell me the current time in Berlin, the weather there, and its population.",
        domains=domains,
        client=ollama_client,
    )

    assert "time" in result.domain
    assert "weather" in result.domain
    assert "geography" in result.domain


async def test_router_crowded_dynamic_manifests_multi_domain(
    domains: list[DomainManifest], ollama_client: AsyncClient
) -> None:
    extra_manifests = [
        DomainManifest(
            name="homelab",
            description="Control smart home devices, lights, switches, Docker containers, and home automation.",
            tools=[],
        ),
        DomainManifest(
            name="media_control",
            description="Play, pause, skip music or podcasts, control Spotify, or adjust audio volume.",
            tools=[],
        ),
        DomainManifest(
            name="notes_and_tasks",
            description="Create, search, or manage reminders, to-do lists, and notes.",
            tools=[],
        ),
    ]
    crowded_domains = [*domains, *extra_manifests]

    result = await intent_router(
        chat_history=[],
        active_goal=None,
        current_prompt="Skip this song and dim the bedroom lights.",
        domains=crowded_domains,
        client=ollama_client,
    )

    assert "media_control" in result.domain
    assert "homelab" in result.domain


# ---------------------------------------------------------------------------
# Hard Tool Selector & Argument Extraction Tests
# ---------------------------------------------------------------------------


async def test_tool_selector_extracts_country_code_for_disambiguation(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    _rationale, requests = await select_tools(
        _with_intent(
            "What is the population of Paris, Texas in the US?",
            "get_population_of_paris_us",
        ),
        "GEOGRAPHY",
        provider_manager.get_tools("geography"),
        client=ollama_client,
    )

    matching = [req for req in requests if req.tool_name == "get_city_info"]
    assert matching, f"Expected get_city_info, got {requests}"
    assert (matching[0].args.get("query") or "").strip().lower() == "paris"
    assert (matching[0].args.get("country_code") or "").strip().upper() == "US"


@pytest.mark.xfail(
    strict=False,
    reason="qwen2.5:3b-instruct occasionally mis-assigns the city arg when extracting args for two geography tools from one sentence",
)
async def test_tool_selector_selects_both_geography_tools_for_mixed_query(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    _rationale, requests = await select_tools(
        _with_intent(
            "What is the capital of France and what is the population of Lyon?",
            "get_capital_of_france_and_population_of_lyon",
        ),
        "GEOGRAPHY",
        provider_manager.get_tools("geography"),
        client=ollama_client,
    )

    by_name = {req.tool_name: req for req in requests}
    assert "get_country_info" in by_name, f"Missing get_country_info in {requests}"
    assert "get_city_info" in by_name, f"Missing get_city_info in {requests}"
    assert (by_name["get_country_info"].args.get("query") or "").strip().lower() == "france"
    assert (by_name["get_city_info"].args.get("query") or "").strip().lower() == "lyon"


@pytest.mark.xfail(
    strict=False,
    reason="qwen2.5:3b-instruct latches onto a distractor country name instead of leaving location empty for local time",
)
async def test_tool_selector_ignores_distractor_location_for_local_time(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    _rationale, requests = await select_tools(
        _with_intent(
            "I was reading about Japan earlier, anyway what time is it here right now?",
            "get_current_local_time",
        ),
        "TIME",
        provider_manager.get_tools("time"),
        client=ollama_client,
    )

    assert len(requests) == 1
    assert requests[0].tool_name == "get_current_time"
    assert requests[0].args.get("location") in (None, "")


async def test_tool_selector_extracts_clean_resolvable_multiword_city(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    _rationale, requests = await select_tools(
        _with_intent(
            "Can you please check if it is currently raining in Quezon City right now?",
            "check_rain_in_quezon_city",
        ),
        "WEATHER",
        provider_manager.get_tools("weather"),
        client=ollama_client,
    )

    assert len(requests) == 1
    assert requests[0].tool_name == "get_weather_by_location"
    extracted = requests[0].args.get("location")
    assert extracted is not None
    resolved = place_service.resolve(extracted)
    assert resolved is not None and resolved.name == "Quezon City"


async def test_tool_selector_does_not_overselect_sibling_geography_tool(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    _rationale, country_requests = await select_tools(
        _with_intent("What is the capital of Germany?", "get_capital_of_germany"),
        "GEOGRAPHY",
        provider_manager.get_tools("geography"),
        client=ollama_client,
    )
    assert [req.tool_name for req in country_requests] == ["get_country_info"]

    _rationale, city_requests = await select_tools(
        _with_intent("What is the population of Lyon?", "get_population_of_lyon"),
        "GEOGRAPHY",
        provider_manager.get_tools("geography"),
        client=ollama_client,
    )
    assert [req.tool_name for req in city_requests] == ["get_city_info"]


# ---------------------------------------------------------------------------
# Hard End-to-End Pipeline + Execution Tests
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=False,
    reason="qwen2.5:3b-instruct occasionally emits only ['geography'] instead of ['time', 'geography'] for combined time+population queries",
)
async def test_pipeline_multi_domain_time_and_geography_executes_both(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    router_resp, selected = await _route_and_select(
        provider_manager,
        ollama_client,
        "What time is it in London and what is its population?",
    )

    assert "time" in router_resp.domain
    assert "geography" in router_resp.domain

    responses = await asyncio.gather(
        *(provider_manager.execute(domain, req) for domain, req in selected)
    )
    responses_by_tool = {
        req.tool_name: resp for (_domain, req), resp in zip(selected, responses)
    }
    assert "get_current_time" in responses_by_tool
    assert "get_city_info" in responses_by_tool
    assert responses_by_tool["get_current_time"].success is True
    assert responses_by_tool["get_current_time"].result["timezone"] == "Europe/London"
    assert responses_by_tool["get_city_info"].success is True
    assert responses_by_tool["get_city_info"].result["name"] == "London"


async def test_pipeline_multi_turn_entity_switch_executes_latest_city(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    history = [
        {"role": "user", "content": "What is the weather in Tokyo?"},
        {"role": "user", "content": "Actually, check Seoul instead."},
    ]
    router_resp, selected = await _route_and_select(
        provider_manager,
        ollama_client,
        prompt="What time is it there right now?",
        chat_history=history,
        active_goal="get_weather_in_seoul",
    )

    assert "time" in router_resp.domain
    assert "seoul" in router_resp.user_intent.lower()
    assert selected, f"Expected selected time tool, got none (intent={router_resp})"

    responses = await asyncio.gather(
        *(provider_manager.execute(domain, req) for domain, req in selected)
    )
    assert any(
        resp.success and resp.result.get("timezone") == "Asia/Seoul"
        for resp in responses
    ), f"Expected Asia/Seoul time response, got {responses}"


@pytest.mark.xfail(
    strict=False,
    reason="qwen2.5:3b-instruct occasionally returns no tools on 'London, Canada' due to strong London->UK prior",
)
async def test_pipeline_disambiguated_city_executes_against_canada(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    router_resp, selected = await _route_and_select(
        provider_manager, ollama_client, "What is the population of London, Canada?"
    )

    assert "geography" in router_resp.domain
    responses = await asyncio.gather(
        *(provider_manager.execute(domain, req) for domain, req in selected)
    )
    assert any(
        resp.success
        and resp.result.get("name") == "London"
        and resp.result.get("country_code") == "CA"
        for resp in responses
    ), f"Expected London (CA) response, got {responses}"


async def test_pipeline_fictional_location_fails_gracefully(
    provider_manager: ProviderManager, ollama_client: AsyncClient
) -> None:
    router_resp, selected = await _route_and_select(
        provider_manager, ollama_client, "What time is it in Wakanda?"
    )

    assert "time" in router_resp.domain
    assert selected, f"Expected get_current_time tool call, got none (intent={router_resp})"

    responses = await asyncio.gather(
        *(provider_manager.execute(domain, req) for domain, req in selected)
    )
    assert all(resp.success is False and resp.error for resp in responses)
