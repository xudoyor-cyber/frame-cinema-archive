"""FRAME Cinema API.

FastAPI backend for the FRAME editorial cinema catalogue.

The application reads the existing `cinema.db` database in read-only mode.
It does not create, migrate, or modify database tables.
"""

from __future__ import annotations

import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Paths and catalogue constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = Path(os.getenv("CINEMA_DB_PATH", str(BASE_DIR / "cinema.db"))).resolve()

FAMILY_RATINGS = ("G", "PG", "TV-Y", "TV-G", "TV-Y7", "TV-Y7-FV")
TEEN_RATINGS = ("TV-PG", "PG-13", "TV-14")
ADULT_RATINGS = ("R", "TV-MA", "NC-17", "ADULT")

EVENING_GENRES = (
    "Comedies",
    "Romantic Movies",
    "Children & Family Movies",
    "TV Comedies",
    "Romantic TV Shows",
)

# The original app displayed the best 10 results by default.
DEFAULT_RESULT_LIMIT = 10
MAX_RESULT_LIMIT = 50


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------

ContentType = Literal["all", "movies", "series", "anime"]
AgeLimit = Literal["all", "family", "kids"]
DurationUnit = Literal["any", "minutes", "seasons"]


class SearchFilters(BaseModel):
    """Filters corresponding to the controls in the previous interface."""

    content_type: ContentType = "all"
    age_limit: AgeLimit = "all"
    genres: list[str] = Field(default_factory=list)
    country: str = "__all__"
    year_from: int | None = None
    year_to: int | None = None
    duration_unit: DurationUnit = "any"
    duration_from: int | None = None
    duration_to: int | None = None
    people_query: str = ""
    mood_evening: bool = False


class SearchRequest(BaseModel):
    query: str = ""
    filters: SearchFilters = Field(default_factory=SearchFilters)
    limit: int = Field(default=DEFAULT_RESULT_LIMIT, ge=1, le=MAX_RESULT_LIMIT)


# ---------------------------------------------------------------------------
# Application and database access
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FRAME Cinema API",
    description="Semantic film and series discovery backed by the existing cinema.db catalogue.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _database_uri() -> str:
    """Build a SQLite URI for a read-only connection."""
    path = quote(DB_PATH.as_posix(), safe="/:\\")
    return f"file:{path}?mode=ro"


def get_connection() -> sqlite3.Connection:
    """Open the supplied database without permitting writes."""
    if not DB_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Database file not found: {DB_PATH.name}. Place cinema.db beside server.py.",
        )
    try:
        connection = sqlite3.connect(_database_uri(), uri=True, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        return connection
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="Could not open cinema.db.") from exc


def read_frame(sql: str, params: list[Any] | tuple[Any, ...] | None = None) -> pd.DataFrame:
    """Read rows into a DataFrame, using parameters for every user value."""
    connection = get_connection()
    try:
        return pd.read_sql_query(sql, connection, params=list(params or []))
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        raise HTTPException(status_code=500, detail="Database query failed.") from exc
    finally:
        connection.close()


def _json_value(value: Any) -> Any:
    """Convert pandas/numpy scalars and missing values to JSON-safe values."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def dataframe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(key): _json_value(value) for key, value in record.items()}
        for record in frame.to_dict(orient="records")
    ]


# ---------------------------------------------------------------------------
# Catalogue metadata and age-rating helpers
# ---------------------------------------------------------------------------


def age_group_key(rating: Any) -> str:
    """Keep the same age-rating groups used by the previous app."""
    normalized = str(rating or "").strip().upper()
    if normalized in FAMILY_RATINGS:
        return "family"
    if normalized in TEEN_RATINGS:
        return "teen"
    if normalized in ADULT_RATINGS:
        return "adult"
    return "unknown"


def load_filter_options() -> dict[str, Any]:
    """Derive filter choices from the columns already present in titles."""
    years = read_frame(
        "SELECT MIN(release_year) AS year_min, MAX(release_year) AS year_max FROM titles"
    )
    countries_raw = read_frame("SELECT country FROM titles")
    genres_raw = read_frame("SELECT listed_in FROM titles")
    duration_raw = read_frame(
        """
        SELECT type, MIN(duration_value) AS duration_min, MAX(duration_value) AS duration_max
        FROM titles
        WHERE duration_value IS NOT NULL
        GROUP BY type
        """
    )

    countries: set[str] = set()
    for value in countries_raw["country"].fillna("").tolist():
        for part in str(value).split(","):
            name = part.strip()
            if name and name.casefold() != "unknown":
                countries.add(name)

    genres: set[str] = set()
    for value in genres_raw["listed_in"].fillna("").tolist():
        for part in str(value).split(","):
            name = part.strip()
            if name:
                genres.add(name)

    duration_bounds: dict[str, dict[str, int]] = {
        "Movie": {"min": 1, "max": 1},
        "TV Show": {"min": 1, "max": 1},
    }
    for row in duration_raw.to_dict(orient="records"):
        if row["duration_min"] is not None and row["duration_max"] is not None:
            duration_bounds[str(row["type"])] = {
                "min": int(row["duration_min"]),
                "max": int(row["duration_max"]),
            }

    if years.empty or pd.isna(years.loc[0, "year_min"]) or pd.isna(years.loc[0, "year_max"]):
        year_min, year_max = 1925, 2021
    else:
        year_min = int(years.loc[0, "year_min"])
        year_max = int(years.loc[0, "year_max"])

    return {
        "year_min": year_min,
        "year_max": year_max,
        "countries": sorted(countries, key=str.casefold),
        "genres": sorted(genres, key=str.casefold),
        "duration_bounds": duration_bounds,
        "evening_genres": [genre for genre in EVENING_GENRES if genre in genres],
    }


# ---------------------------------------------------------------------------
# Parameterized SQL filter construction
# ---------------------------------------------------------------------------


def build_filter_sql(filters: SearchFilters, options: dict[str, Any]) -> tuple[str, list[Any]]:
    """Build the same filter predicates as app.py, without interpolating input."""
    clauses = ["release_year BETWEEN ? AND ?"]
    year_from = filters.year_from if filters.year_from is not None else options["year_min"]
    year_to = filters.year_to if filters.year_to is not None else options["year_max"]
    if year_from > year_to:
        year_from, year_to = year_to, year_from
    params: list[Any] = [int(year_from), int(year_to)]

    if filters.content_type == "movies":
        clauses.append("type = 'Movie' AND is_anime = 0")
    elif filters.content_type == "series":
        clauses.append("type = 'TV Show' AND is_anime = 0")
    elif filters.content_type == "anime":
        clauses.append("is_anime = 1")

    if filters.age_limit == "family":
        allowed = FAMILY_RATINGS + TEEN_RATINGS
        placeholders = ", ".join("?" for _ in allowed)
        clauses.append(f"UPPER(TRIM(COALESCE(rating, ''))) IN ({placeholders})")
        params.extend(allowed)
    elif filters.age_limit == "kids":
        placeholders = ", ".join("?" for _ in FAMILY_RATINGS)
        clauses.append(f"UPPER(TRIM(COALESCE(rating, ''))) IN ({placeholders})")
        params.extend(FAMILY_RATINGS)

    if filters.country != "__all__":
        clauses.append("(',' || REPLACE(COALESCE(country, ''), ', ', ',') || ',') LIKE ?")
        params.append(f"%,{filters.country},%")

    if filters.genres:
        genre_conditions: list[str] = []
        for genre in filters.genres:
            genre_conditions.append(
                "(',' || REPLACE(COALESCE(listed_in, ''), ', ', ',') || ',') LIKE ?"
            )
            params.append(f"%,{genre},%")
        clauses.append("(" + " OR ".join(genre_conditions) + ")")

    if filters.mood_evening and options["evening_genres"]:
        mood_conditions: list[str] = []
        for genre in options["evening_genres"]:
            mood_conditions.append(
                "(',' || REPLACE(COALESCE(listed_in, ''), ', ', ',') || ',') LIKE ?"
            )
            params.append(f"%,{genre},%")
        clauses.append("(" + " OR ".join(mood_conditions) + ")")

    if filters.duration_unit in ("minutes", "seasons"):
        duration_type = "Movie" if filters.duration_unit == "minutes" else "TV Show"
        if filters.content_type in ("all", "anime"):
            clauses.append("type = ?")
            params.append(duration_type)

        bounds = options["duration_bounds"].get(duration_type, {"min": 1, "max": 1})
        duration_from = filters.duration_from if filters.duration_from is not None else bounds["min"]
        duration_to = filters.duration_to if filters.duration_to is not None else bounds["max"]
        if duration_from > duration_to:
            duration_from, duration_to = duration_to, duration_from
        clauses.append("duration_value BETWEEN ? AND ?")
        params.extend([int(duration_from), int(duration_to)])

    people_query = filters.people_query.strip()
    if people_query:
        escaped = people_query.replace("!", "!!").replace("%", "!%").replace("_", "!_")
        clauses.append('(director LIKE ? ESCAPE \'!\' OR "cast" LIKE ? ESCAPE \'!\')')
        params.extend([f"%{escaped}%", f"%{escaped}%"])

    sql = (
        "SELECT * FROM titles WHERE "
        + " AND ".join(clauses)
        + " ORDER BY release_year DESC, title COLLATE NOCASE ASC"
    )
    return sql, params


# ---------------------------------------------------------------------------
# Original semantic search: TF-IDF + cosine similarity
# ---------------------------------------------------------------------------


def recommend(frame: pd.DataFrame, query: str, limit: int = DEFAULT_RESULT_LIMIT) -> pd.DataFrame:
    """Rank descriptions exactly as the former app.py implementation did."""
    descriptions = frame["description"].fillna("").astype(str)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        strip_accents="unicode",
        min_df=1,
    )
    try:
        matrix = vectorizer.fit_transform(descriptions)
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, matrix).ravel()
    except ValueError:
        scores = [0.0] * len(frame)

    ranked = frame.copy()
    ranked["score"] = scores
    ranked = ranked.sort_values(
        ["score", "release_year", "title"],
        ascending=[False, False, True],
        kind="stable",
    )
    return ranked.head(limit)


def serialize_result(row: dict[str, Any]) -> dict[str, Any]:
    """Add presentation metadata while leaving the original catalogue values intact."""
    rating = row.get("rating")
    score = max(0.0, min(1.0, float(row.get("score") or 0.0)))
    content_type = row.get("type")
    is_anime = int(row.get("is_anime") or 0) == 1
    if is_anime:
        type_key = "anime"
    elif content_type == "Movie":
        type_key = "movie"
    else:
        type_key = "series"

    return {
        **{key: _json_value(value) for key, value in row.items()},
        "score": score,
        "score_percent": round(score * 100, 1),
        "age_group": age_group_key(rating),
        "type_key": type_key,
    }


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Serve the custom frontend at the root URL."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="static/index.html was not found.")
    return FileResponse(index_file, media_type="text/html")


@app.get("/api/options")
def api_options() -> dict[str, Any]:
    """Return the catalogue-derived choices needed to render all filters."""
    return load_filter_options()


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    """Return search examples and quick-mood filters for the editorial UI."""
    options = load_filter_options()
    fresh_from = max(options["year_min"], options["year_max"] - 4)
    movie_bounds = options["duration_bounds"].get("Movie", {"min": 1, "max": 90})
    short_to = min(movie_bounds["max"], 90)
    short_from = min(movie_bounds["min"], short_to)

    return {
        "search_examples": [
            {
                "id": "noir",
                "label": {"ru": "Неонуар", "en": "Neo-noir"},
                "query": "dark detective mystery in a rainy city",
            },
            {
                "id": "magic",
                "label": {"ru": "Магия и дружба", "en": "Magic & friendship"},
                "query": "magical school, friendship and adventure",
            },
            {
                "id": "comedy",
                "label": {"ru": "Лёгкая комедия", "en": "Light comedy"},
                "query": "light family comedy for a relaxing evening",
            },
        ],
        "moods": [
            {
                "id": "evening",
                "label": {"ru": "На вечер", "en": "For the evening"},
                "description": {
                    "ru": "Комедии, романтика и семейные истории",
                    "en": "Comedy, romance and family stories",
                },
                "filters": {"mood_evening": True},
            },
            {
                "id": "short",
                "label": {"ru": "До 90 минут", "en": "Under 90 minutes"},
                "description": {
                    "ru": "Фильмы продолжительностью не более 90 минут",
                    "en": "Movies running no longer than 90 minutes",
                },
                "filters": {
                    "content_type": "movies",
                    "duration_unit": "minutes",
                    "duration_from": short_from,
                    "duration_to": short_to,
                },
            },
            {
                "id": "fresh",
                "label": {"ru": "Свежие новинки", "en": "Recent releases"},
                "description": {
                    "ru": f"Последние пять лет каталога: {fresh_from}–{options['year_max']}",
                    "en": f"The latest five catalogue years: {fresh_from}–{options['year_max']}",
                },
                "filters": {"year_from": fresh_from, "year_to": options["year_max"]},
            },
        ],
    }


@app.post("/api/search")
def api_search(payload: SearchRequest) -> dict[str, Any]:
    """Filter the catalogue and rank the remaining descriptions semantically."""
    options = load_filter_options()
    sql, params = build_filter_sql(payload.filters, options)
    filtered = read_frame(sql, params)

    if filtered.empty or not payload.query.strip():
        return {
            "query": payload.query,
            "filtered_count": int(len(filtered)),
            "returned_count": 0,
            "results": [],
        }

    matches = recommend(filtered, payload.query.strip(), limit=payload.limit)
    results = [serialize_result(row) for row in dataframe_records(matches)]

    return {
        "query": payload.query,
        "filtered_count": int(len(filtered)),
        "returned_count": int(len(results)),
        "results": results,
    }


@app.get("/api/analytics")
def api_analytics() -> dict[str, Any]:
    """Return the same three catalogue analytics views as the old app.py."""
    frame = read_frame("SELECT type, rating, release_year, listed_in FROM titles")
    if frame.empty:
        return {
            "total": 0,
            "adult_count": 0,
            "by_type": [],
            "by_genre": [],
            "by_year": [],
        }

    frame["age_key"] = (
        frame["rating"].fillna("").astype(str).str.strip().str.upper().map(age_group_key)
    )
    frame["type_key"] = frame["type"].map({"Movie": "movie", "TV Show": "series"}).fillna("other")

    by_type = (
        frame.groupby(["type_key", "age_key"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    genre_counter: Counter[str] = Counter()
    for value in frame["listed_in"].fillna("").astype(str):
        genre_counter.update(part.strip() for part in value.split(",") if part.strip())
    by_genre = pd.DataFrame(genre_counter.most_common(10), columns=["genre", "count"])

    by_year = (
        frame.groupby("release_year")
        .size()
        .reset_index(name="count")
        .sort_values("release_year")
    )

    return {
        "total": int(len(frame)),
        "adult_count": int((frame["age_key"] == "adult").sum()),
        "by_type": dataframe_records(by_type),
        "by_genre": dataframe_records(by_genre),
        "by_year": dataframe_records(by_year),
    }


# ---------------------------------------------------------------------------
# Run with: uvicorn server:app --reload
# ---------------------------------------------------------------------------
