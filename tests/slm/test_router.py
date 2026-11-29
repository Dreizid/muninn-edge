import pytest

from butler.models.enums import Domain
from butler.models.models import Intent
from butler.router import intent_router

pytestmark = pytest.mark.slm


@pytest.mark.parametrize(
    ("prompt", "expected_domain"),
    [
        # English single-turn queries
        ("What time is it right now?", Domain.TIME),
        ("What time is it in Tokyo?", Domain.TIME),
        ("What is the weather in Manila today?", Domain.WEATHER),
        ("Is it raining outside?", Domain.WEATHER),
        ("What is the capital of Japan?", Domain.GEOGRAPHY),
        ("What is the population of Paris?", Domain.GEOGRAPHY),
        ("Hey there, how are you doing?", Domain.CONVERSATION),
        ("Turn off the living room lights.", Domain.HOMELAB),
        ("Pause the Spotify music.", Domain.MEDIA_CONTROL),
        ("Add buy milk to my to-do list.", Domain.NOTES_AND_TASKS),
        # Taglish / Tagalog single-turn queries (paused until Taglish normalization is added)
        # ("Anong oras na ngayon?", Domain.TIME),
        # ("Anong oras na sa Japan?", Domain.TIME),
        # ("Kamusta ang panahon sa Tagaytay?", Domain.WEATHER),
        # ("Umuulan ba diyan sa Cebu?", Domain.WEATHER),
        # ("Ano ang capital ng Philippines?", Domain.GEOGRAPHY),
        # ("Magandang umaga!", Domain.CONVERSATION),
    ],
)
def test_single_turn_domain_classification(prompt: str, expected_domain: Domain) -> None:
    result = intent_router(chat_history=[], active_goal=None, current_prompt=prompt)

    assert isinstance(result, Intent)
    assert result.rationale.strip()
    assert result.user_intent.strip()
    assert expected_domain in result.domain


def test_continuation_preserves_topic_and_updates_entity() -> None:
    history = [{"role": "user", "content": "What time is it?"}]
    result = intent_router(
        chat_history=history,
        active_goal="get_current_time",
        current_prompt="How about in Japan?",
    )

    assert result.is_new_topic is False
    assert Domain.TIME in result.domain
    assert "japan" in result.user_intent.lower()


def test_pronoun_resolution_from_recent_turn() -> None:
    history = [{"role": "user", "content": "What's the weather in Manila?"}]
    result = intent_router(
        chat_history=history,
        active_goal="get_weather_manila",
        current_prompt="What time is it there?",
    )

    assert Domain.TIME in result.domain
    assert "manila" in result.user_intent.lower()


def test_topic_switch_marks_new_topic() -> None:
    history = [{"role": "user", "content": "What time is it in Tokyo?"}]
    result = intent_router(
        chat_history=history,
        active_goal="get_time_in_tokyo",
        current_prompt="Turn off the bedroom lights.",
    )

    assert result.is_new_topic is True
    assert Domain.HOMELAB in result.domain


def test_multi_domain_query() -> None:
    result = intent_router(
        chat_history=[],
        active_goal=None,
        current_prompt="What time is it in Tokyo and what is the weather there?",
    )

    assert Domain.TIME in result.domain
    assert Domain.WEATHER in result.domain
