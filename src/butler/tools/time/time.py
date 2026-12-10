import zoneinfo
from datetime import datetime


def get_current_time(timezone: str) -> datetime:
    """Return the current timezone-aware datetime for the given IANA timezone."""
    tz = zoneinfo.ZoneInfo(timezone)
    return datetime.now(tz)
