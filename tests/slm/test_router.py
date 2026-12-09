import pytest
from muninn.spec import DomainManifest

from butler.router import GENERAL_DOMAIN, Intent, intent_router

pytestmark = pytest.mark.slm


@pytest.mark.parametrize(
    ("prompt", "expected_domain"),
    [
        # English single-turn queries
        ("What time is it right now?", "time"),
        ("What time is it in Tokyo?", "time"),
        ("What is the weather in Manila today?", "weather"),
        ("Is it raining outside?", "weather"),
        ("What is the capital of Japan?", "geography"),
        ("What is the population of Paris?", "geography"),
        ("Hey there, how are you doing?", GENERAL_DOMAIN),
        # Taglish / Tagalog single-turn queries (paused until Taglish normalization is added)
        # ("Anong oras na ngayon?", "time"),
        # ("Anong oras na sa Japan?", "time"),
        # ("Kamusta ang panahon sa Tagaytay?", "weather"),
        # ("Umuulan ba diyan sa Cebu?", "weather"),
        # ("Ano ang capital ng Philippines?", "geography"),
        # ("Magandang umaga!", GENERAL_DOMAIN),
    ],
)
def test_single_turn_domain_classification(
    domains: list[DomainManifest], prompt: str, expected_domain: str
) -> None:
    result = intent_router(
        chat_history=[], active_goal=None, current_prompt=prompt, domains=domains
    )

    assert isinstance(result, Intent)
    assert result.rationale.strip()
    assert result.user_intent.strip()
    assert expected_domain in result.domain


def test_continuation_preserves_topic_and_updates_entity(
    domains: list[DomainManifest],
) -> None:
    history = [{"role": "user", "content": "What time is it?"}]
    result = intent_router(
        chat_history=history,
        active_goal="get_current_time",
        current_prompt="How about in Japan?",
        domains=domains,
    )

    assert result.is_new_topic is False
    assert "time" in result.domain
    assert "japan" in result.user_intent.lower()


def test_pronoun_resolution_from_recent_turn(domains: list[DomainManifest]) -> None:
    history = [{"role": "user", "content": "What's the weather in Manila?"}]
    result = intent_router(
        chat_history=history,
        active_goal="get_weather_manila",
        current_prompt="What time is it there?",
        domains=domains,
    )

    assert "time" in result.domain
    assert "manila" in result.user_intent.lower()


def test_topic_switch_marks_new_topic(domains: list[DomainManifest]) -> None:
    history = [{"role": "user", "content": "What time is it in Tokyo?"}]
    result = intent_router(
        chat_history=history,
        active_goal="get_time_in_tokyo",
        current_prompt="What is the capital of Brazil?",
        domains=domains,
    )

    assert result.is_new_topic is True
    assert "geography" in result.domain


def test_multi_domain_query(domains: list[DomainManifest]) -> None:
    result = intent_router(
        chat_history=[],
        active_goal=None,
        current_prompt="What time is it in Tokyo and what is the weather there?",
        domains=domains,
    )

    assert "time" in result.domain
    assert "weather" in result.domain


def test_dynamic_domain_manifest_routing(domains: list[DomainManifest]) -> None:
    homelab_manifest = DomainManifest(
        name="homelab",
        description="Control smart home devices, lights, switches, and home automation.",
        tools=[],
    )
    extended_domains = [*domains, homelab_manifest]

    result = intent_router(
        chat_history=[],
        active_goal=None,
        current_prompt="Turn off the living room lights.",
        domains=extended_domains,
    )

    assert isinstance(result, Intent)
    assert "homelab" in result.domain
