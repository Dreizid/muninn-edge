"""
One time ingestion script for GeoNames data.
The data will be used to lookup places and get the IAMA timezone.
"""

from os.path import exists
import sqlite3
import csv

from pathlib import Path


DB_PATH = Path("data/places.db")
GEONAMES_FILE = Path("data/cities15000.txt")
COUNTRIES_FILE = Path("data/countryInfo.txt")


def init_db(conn: sqlite3.Connection) -> None:
    """
    Intialize relation and full-text search tables with indexes.
    """
    with conn:
        conn.executescript("""
            DROP TABLE IF EXISTS places;
            DROP TABLE IF EXISTS places_fts;

            CREATE TABLE places (
                geoname_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                ascii_name TEXT NOT NULL,
                country_code TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                timezone TEXT NOT NULL,
                population INTEGER NOT NULL
            );

            CREATE VIRTUAL TABLE places_fts USING fts5(
                name,
                alternatenames,
                content='places',
                content_rowid='geoname_id'
            );

            CREATE INDEX idx_places_name ON places(name COLLATE NOCASE);
            CREATE INDEX idx_places_ascii ON places(ascii_name COLLATE NOCASE);
            CREATE INDEX idx_places_pop ON places(population DESC);
        """)

        conn.executescript("""
            DROP TABLE IF EXISTS countries;

            CREATE TABLE countries (
                iso_alpha2 TEXT PRIMARY KEY,
                name TEXT NOT NULL COLLATE NOCASE,
                capital TEXT NOT NULL,
                continent TEXT NOT NULL,
                equivalent_fips TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_countries_name ON countries(name COLLATE NOCASE);
                           """)


def populate_database(conn: sqlite3.Connection) -> None:
    """
    Read GeoNames TSV and batch insert into SQlite.
    """

    places_batch = []
    fts_batch = []

    with open(GEONAMES_FILE, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row:
                continue

            geoname_id = int(row[0])
            name = row[1]
            ascii_name = row[2]
            alt_names = row[3]
            lat = float(row[4])
            lon = float(row[5])
            country = row[8]
            pop = int(row[14]) if row[14] else 0
            tz = row[17]

            places_batch.append(
                (geoname_id, name, ascii_name, country, lat, lon, tz, pop)
            )
            fts_batch.append((geoname_id, name, alt_names))

    with conn:
        conn.executemany(
            "INSERT INTO places VALUES (?, ?, ?, ?, ?, ?, ?, ?)", places_batch
        )
        conn.executemany(
            "INSERT INTO places_fts(rowid, name, alternatenames) VALUES (?, ?, ?)",
            fts_batch,
        )

    countries = []
    with open(COUNTRIES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue

            cols = line.split("\t")
            if len(cols) <= 8:
                continue

            # 0: ISO2, 4: Country Name, 5: Capital City, 8: Continent
            iso2 = cols[0].strip()
            name = cols[4].strip()
            capital = cols[5].strip()
            continent = cols[8].strip()

            countries.append((iso2, name, capital, continent))

    with conn:
        conn.executemany(
            "INSERT INTO countries (iso_alpha2, name, capital, continent) VALUES (?, ?, ?, ?)",
            countries,
        )


if __name__ == "__main__":
    if not exists(GEONAMES_FILE):
        raise FileNotFoundError(
            f"Missing {GEONAMES_FILE}. Run: curl -O https://download.geonames.org/export/dump/cities15000.zip && unzip -d data cities15000.zip "
        )

    if not exists(COUNTRIES_FILE):
        raise FileNotFoundError(
            f"Missing {COUNTRIES_FILE}. Run: curl -O https://download.geonames.org/export/dump/countryInfo.txt && mv countryInfo.txt data/"
        )
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    populate_database(conn)
    conn.close()
    print(
        f"Successfully generated {DB_PATH.resolve()} ({DB_PATH.stat().st_size / (1024 * 1024):.2f} MB)"
    )
