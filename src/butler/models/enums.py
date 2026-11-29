from enum import Enum


class Domain(str, Enum):
    """Supported operational domains for the butler intent router."""

    TIME = "TIME"
    GEOGRAPHY = "GEOGRAPHY"
    WEATHER = "WEATHER"
    GENERAL_KNOWLEDGE = "GENERAL_KNOWLEDGE"
    CONVERSATION = "CONVERSATION"
    NOTES_AND_TASKS = "NOTES_AND_TASKS"
    MEDIA_CONTROL = "MEDIA_CONTROL"
    HOMELAB = "HOMELAB"


class ToolEnum(str, Enum):
    """Available tool function names recognized by dispatchers."""

    GET_CURRENT_TIME = "get_current_time"
    GET_CITY_INFO = "get_city_info"
    GET_COUNTRY_INFO = "get_country_info"
