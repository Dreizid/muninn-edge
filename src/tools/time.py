import zoneinfo
from datetime import datetime

# TO DO: Extract this to a central config file
USER_TIMEZONE = "Asia/Manila"


def get_current_time(location: str = "local"):
    """
    Gets the current time, date and current week for a location.
    Args:
        location: The location to get the information from. Formatted in IAMA. Example: 'Asia/Manila'. Default's to the user's configured locale
    """
    now = datetime.now()
    return now.strftime("%-I:%M %p")
