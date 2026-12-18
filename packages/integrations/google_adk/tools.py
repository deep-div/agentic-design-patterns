import functools
import json

from packages.core.logger import logger
from packages.integrations.shared.citations import attach_citations
from packages.ingestion.search.query import search_hybrid
from packages.ingestion.search.web import search_web
from packages.ingestion.search.weather import get_weather

LIMIT = 10

MAX_QUERIES_WEB = 1
MAX_QUERIES_WEATHER = 2
MAX_QUERIES_BOOKS = 2
MAX_QUERIES_FLIGHTS = 2
MAX_QUERIES_NEWS = 2
MAX_QUERIES_PAPERS = 2
MAX_QUERIES_PRODUCTS = 2
MAX_QUERIES_REPORTS = 2
MAX_QUERIES_RESTAURANTS = 2


def _safe(fn):
    """Catch any exception raised by a tool function and return an error
    payload instead of propagating it. ADK (like the other frameworks here)
    can execute multiple tool calls from one model turn — one tool raising
    can abort the batch before the *other* calls' results are ever recorded,
    leaving their tool_call_ids permanently unanswered and the next model
    call rejected by the API."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            logger.warning(json.dumps({
                "event": "tool call failed",
                "tool": fn.__name__,
                "error": str(exc),
            }, default=str))
            return [{"error": f"{fn.__name__} failed: {exc}"}]

    return wrapper


def _dedup_key(record: dict) -> str:
    """Stable identity for a result record, regardless of dataset schema."""
    return json.dumps(record, sort_keys=True)


def _grouped_search(queries: list[str], dataset: str, max_queries: int) -> list[dict]:
    """Run hybrid search once per query (capped at max_queries), keeping each
    query's candidates in their own group so it's clear which query surfaced
    which result. A candidate already shown under an earlier query is skipped
    in later groups instead of repeating it."""
    queries = queries[:max_queries]
    seen: set[str] = set()
    groups: list[dict] = []

    for query in queries:
        hits = search_hybrid(query, dataset, LIMIT)
        fresh = []
        for record in hits:
            key = _dedup_key(record)
            if key in seen:
                continue
            seen.add(key)
            fresh.append(record)
        groups.append({"query": query, "results": attach_citations(fresh)})

    return groups


@_safe
def web_search(query: str) -> list[dict]:
    """Live keyword search across the open web via LangSearch. Use this when
    the question needs current/real-world information that isn't in the
    ingested datasets — news events, general facts, documentation,
    anything outside books/flights/news/papers/products/reports/
    restaurants. Returns a list of web page results (title, url, snippet).
    Takes a single query (max 1) — unlike the dataset search tools, this does
    not fuse multiple queries; call it again with a reformulated query if the
    first search doesn't return what's needed.

    Args:
        query: The search query.

    Returns:
        A list of web page results (title, url, snippet, cite_id).
    """
    return attach_citations(search_web(query, LIMIT))


@_safe
def weather(locations: list[str], days: int = 1) -> list[dict]:
    """Current conditions plus forecast for one or more locations via
    WeatherAPI.com.

    Args:
        locations: City names, place names, or coordinates — pass up to 2 at
            once (extra ones beyond 2 are ignored) to compare weather across
            several places in one call instead of calling this tool
            repeatedly.
        days: How many days of forecast to include per location (default 1,
            i.e. today only); increase it to get a multi-day outlook.

    Returns:
        A list with, for each location, current temperature, feels-like,
        condition, humidity, wind, and a per-day forecast (min/max temp,
        condition, chance of rain).
    """
    locations = locations[:MAX_QUERIES_WEATHER]
    return [get_weather(location, days) for location in locations]


@_safe
def search_books(queries: list[str]) -> list[dict]:
    """Search over the books dataset. Each book record contains: title,
    author, genre, tags.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries to cover different angles — e.g. a
            genre-based query plus an author- or title-based query, or a few
            different keyword/synonym phrasings of the same request —
            instead of one long combined query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "books", MAX_QUERIES_BOOKS)


@_safe
def search_flights(queries: list[str]) -> list[dict]:
    """Search over the flights dataset. Each flight record contains:
    flight_number, airline, operated_by, origin, destination,
    departure_time, arrival_time, layovers, aircraft, status.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries for different angles — e.g. one query by
            route (origin/destination), one by airline, one by flight number
            or time window — instead of one long combined query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "flights", MAX_QUERIES_FLIGHTS)


@_safe
def search_news(queries: list[str]) -> list[dict]:
    """Search over the news dataset. Each news record contains: headline,
    summary, body, category, subcategory, tags, published_at, updated_at,
    source, author, url, image_url, image_caption, image_credit, language,
    country, status.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries to cover different angles — e.g. different
            keyword phrasings, a broader topic query plus a narrower
            entity/event-specific query, or separate queries per sub-topic —
            instead of one long combined query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "news", MAX_QUERIES_NEWS)


@_safe
def search_papers(queries: list[str]) -> list[dict]:
    """Search over the research papers dataset. Each paper record contains:
    title, abstract, authors, keywords, publication.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries for different angles — e.g. a query by
            topic/keywords, another by author, another using alternate
            terminology or synonyms for the same concept — instead of one
            long combined query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "papers", MAX_QUERIES_PAPERS)


@_safe
def search_products(queries: list[str]) -> list[dict]:
    """Search over the products dataset. Each product record contains: sku,
    name, brand, category, currency, availability, images, created_at,
    updated_at.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries to cover different angles — e.g. a
            brand-based query, a category-based query, and a
            feature/keyword-based query — instead of one long combined
            query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "products", MAX_QUERIES_PRODUCTS)


@_safe
def search_reports(queries: list[str]) -> list[dict]:
    """Search over the reports dataset. Each report record contains: title,
    type, status, createdAt, author, period, department, summary, metrics,
    sections, tags, dataSource.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries for different angles — e.g. a department-
            or period-based query, a report-type query, and a topic/keyword
            query — instead of one long combined query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "reports", MAX_QUERIES_REPORTS)


@_safe
def search_restaurants(queries: list[str]) -> list[dict]:
    """Search over the restaurants dataset. Each restaurant record contains:
    name, description, url, cuisines, isPureVeg, dishes, address.

    Args:
        queries: Up to 2 search queries (extra ones beyond 2 are ignored).
            Use multiple queries to cover different angles — e.g. a
            cuisine-based query, a dish-based query, and a location-based
            query — instead of one long combined query.

    Returns:
        Results grouped by query, so it's clear which query surfaced which
        result; a result already shown under an earlier query is not
        repeated.
    """
    return _grouped_search(queries, "restaurants", MAX_QUERIES_RESTAURANTS)
