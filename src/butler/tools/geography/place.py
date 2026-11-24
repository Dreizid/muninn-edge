import sqlite3
from pathlib import Path

from butler.models.models import BaseToolOutput


class CityInfo(BaseToolOutput):
    """
    Canonical city metadata.
    """

    name: str
    country_code: str
    latitude: float
    longitude: float
    timezone: str
    population: int

    def to_context_str(self) -> str:
        """Render a concise sentence optimized for LLM context injection.

        Returns:
            A clean natural language string without unnecessary JSON tokens or syntax.
        """
        pop_display = (
            f"{self.population:,}" if self.population is not None else "unknown"
        )
        return (
            f"City: {self.name} ({self.country_code}) | "
            f"Population: {pop_display} | "
            f"Coordinates: {self.latitude:.4f}, {self.longitude:.4f} | "
            f"Timezone: {self.timezone}."
        )


class CountryInfo(BaseToolOutput):
    """
    Canonical country metadata.
    """

    iso2: str
    name: str
    capital: str
    continent: str

    def to_context_str(self) -> str:
        """Render a concise sentence optimized for LLM context injection.

        Returns:
            A clean natural language string without unnecessary JSON tokens or syntax.
        """
        capital_display = self.capital if self.capital else "Unknown"
        return (
            f"Country: {self.name} ({self.iso2}) | "
            f"Capital: {capital_display} | "
            f"Continent: {self.continent}."
        )


class PlaceService:
    def __init__(self, db_path: Path = Path("data/places.db")):
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            uri = f"file:{self._db_path}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True)
            self._conn.row_factory = sqlite3.Row

        return self._conn

    def resolve(self, query: str) -> CityInfo | None:
        """
        Resolve's a query into a canonical city metadata.
        """
        place = self.resolve_city(query)
        if place:
            return place

        country = self.resolve_country(query)
        if country and country.capital:
            capital_place = self.resolve_city(country.capital, country.iso2)
            if capital_place:
                return capital_place

        return None

    def resolve_city(
        self, query: str, country_code: str | None = None
    ) -> CityInfo | None:
        """
        Gets coordinates, timezone, and population for a city.
        Args:
            query: Exact city name only (e.g., "Paris", "Tokyo").
            country_code: (optional) 2-letter ISO country code (e.g., "US", "JP") to disambiguate identical city names.
        """

        clean = query.strip().lower()
        cursor = self.conn.cursor()

        if country_code:
            cursor.execute(
                """
                SELECT name, country_code, latitude, longitude, timezone, population
                FROM places
                WHERE (name = ? COLLATE NOCASE OR ascii_name = ? COLLATE NOCASE)
                  AND country_code = ? COLLATE NOCASE
                ORDER BY population DESC
                LIMIT 1
                """,
                (clean, clean, country_code),
            )
        else:
            cursor.execute(
                """
                SELECT name, country_code, latitude, longitude, timezone, population
                FROM places
                WHERE name = ? COLLATE NOCASE OR ascii_name = ? COLLATE NOCASE
                ORDER BY population DESC
                LIMIT 1
                """,
                (clean, clean),
            )

        row = cursor.fetchone()
        if not row:
            return None
        return CityInfo(**dict(row))
        # TO DO: implement FTS for prefix query matching

    def resolve_country(self, query: str) -> CountryInfo | None:
        """
        Gets capital city, continent, ISO-2 code, and primary timezone for a country.
        Args:
            query: Exact country name (e.g., "Japan", "Brazil") or 2-letter ISO code (e.g., "JP").
        """
        clean = query.strip().lower()
        cursor = self.conn.cursor()

        cursor.execute(
            """
            SELECT iso_alpha2 AS iso2, name, capital, continent
            FROM countries 
            WHERE name = ? COLLATE NOCASE 
               OR iso_alpha2 = ? COLLATE NOCASE
            LIMIT 1
            """,
            (clean, clean),
        )

        country_row = cursor.fetchone()
        if not country_row:
            return None

        return CountryInfo(**dict(country_row))


place_service = PlaceService()
