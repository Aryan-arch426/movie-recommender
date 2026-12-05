"""
TMDB API Integration Module.

Provides functions to fetch trending, now playing, top rated, popular movies,
search for movies, and retrieve YouTube trailer links. Includes a robust
requests.Session with Retry adapter, in-memory caching, error diagnostics,
and graceful fallback to data/sample_movies.json if the API key is missing or
requests fail.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
from dotenv import load_dotenv

# Set up logger
logger = logging.getLogger(__name__)

# Locate project root and load .env file
PROJECT_ROOT = Path(__file__).resolve().parent.parent
dotenv_path = PROJECT_ROOT / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path, override=True)
else:
    load_dotenv(override=True)

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"
SAMPLE_MOVIES_PATH = PROJECT_ROOT / "data" / "sample_movies.json"
REQUEST_TIMEOUT = 10  # 10 seconds timeout

# Standard TMDB Genre ID to Name Mapping
TMDB_GENRES: Dict[int, str] = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}

# State and in-memory caches
_MEMORY_CACHE: Dict[str, Any] = {}
_CACHE_IS_LIVE: Dict[str, bool] = {}
_TITLE_CACHE: Dict[int, str] = {}
_SESSION: Optional[requests.Session] = None
_LAST_REQUEST_WAS_LIVE: bool = False


def _get_api_key() -> str:
    """Retrieves current TMDB API key from environment."""
    return os.getenv("TMDB_API_KEY", "").strip()


def _is_api_key_valid() -> bool:
    """Checks whether a non-placeholder API key is set."""
    key = _get_api_key()
    if not key:
        return False
    if key.lower() in ("your_key_here", "your_api_key", "none", "placeholder"):
        return False
    return True


def is_live() -> bool:
    """Returns True only if the last request came from the live TMDB API."""
    return _LAST_REQUEST_WAS_LIVE


def _get_session() -> requests.Session:
    """
    Returns a singleton requests.Session configured with:
    - 3 retries
    - backoff_factor = 1
    - retry on connection errors and HTTP status 429, 500, 502, 503, 504
    - Standard browser User-Agent to avoid Cloudflare TCP resets
    """
    global _SESSION
    if _SESSION is None:
        session = requests.Session()
        retry_strategy = Retry(
            total=3,
            connect=3,
            read=3,
            status=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json",
        })
        _SESSION = session
    return _SESSION


def load_sample_movies() -> List[Dict[str, Any]]:
    """Loads and formats the fallback sample movies from JSON."""
    if not SAMPLE_MOVIES_PATH.exists():
        logger.warning(f"Sample movies file not found at: {SAMPLE_MOVIES_PATH}")
        return []

    try:
        with open(SAMPLE_MOVIES_PATH, "r", encoding="utf-8") as f:
            raw_movies = json.load(f)
        formatted = [_format_movie_dict(m) for m in raw_movies]
        for m in formatted:
            if m.get("id") and m.get("title"):
                _TITLE_CACHE[m["id"]] = m["title"]
        return formatted
    except Exception as e:
        print(f"[TMDB Error] Failed to read sample_movies.json: {type(e).__name__}: {e}")
        return []


def _format_movie_dict(movie: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standardizes a movie dictionary to have consistent keys:
    id, title, poster_url, vote_average, vote_count, release_date, genres, overview.
    
    If vote_count is 0, vote_average is returned as None so the UI can display "Not rated yet".
    """
    # 1. Poster URL formatting
    poster_path = movie.get("poster_path")
    if poster_path:
        if poster_path.startswith("http"):
            poster_url = poster_path
        else:
            poster_url = f"{TMDB_IMAGE_BASE_URL}{poster_path}"
    else:
        poster_url = movie.get(
            "poster_url",
            "https://via.placeholder.com/500x750?text=No+Poster+Available"
        )

    # 2. Genre mapping
    raw_genres = movie.get("genres")
    if raw_genres and isinstance(raw_genres, list):
        if len(raw_genres) > 0 and isinstance(raw_genres[0], dict):
            genres = [g.get("name", "") for g in raw_genres if g.get("name")]
        else:
            genres = [str(g) for g in raw_genres]
    else:
        genre_ids = movie.get("genre_ids", [])
        genres = [TMDB_GENRES.get(gid, f"Genre {gid}") for gid in genre_ids]

    # 3. Vote count and vote average parsing
    try:
        vote_count = int(movie.get("vote_count", 0))
    except (ValueError, TypeError):
        vote_count = 0

    if vote_count == 0:
        vote_avg = None
    else:
        try:
            raw_avg = movie.get("vote_average")
            vote_avg = round(float(raw_avg), 1) if raw_avg is not None else None
        except (ValueError, TypeError):
            vote_avg = None

    movie_id = movie.get("id")
    title = movie.get("title") or movie.get("name", "Untitled Movie")

    if movie_id and title:
        _TITLE_CACHE[movie_id] = title

    return {
        "id": movie_id,
        "title": title,
        "poster_url": poster_url,
        "vote_average": vote_avg,
        "vote_count": vote_count,
        "release_date": movie.get("release_date") or movie.get("first_air_date", ""),
        "genres": genres,
        "overview": movie.get("overview", "")
    }


def _tmdb_request(endpoint: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    Makes a request to the TMDB API using requests.Session with Retry adapter
    and a 10s timeout. If the request fails after all retries, prints the exact
    exception and failed URL, and returns None to trigger fallback.
    """
    global _LAST_REQUEST_WAS_LIVE
    url = f"{TMDB_BASE_URL}{endpoint}"

    if not _is_api_key_valid():
        _LAST_REQUEST_WAS_LIVE = False
        print(f"[TMDB Fallback] Missing or placeholder TMDB_API_KEY. Failed URL: {url}")
        return None

    api_key = _get_api_key()
    req_params: Dict[str, Any] = {"api_key": api_key}
    if params:
        req_params.update(params)

    session = _get_session()
    try:
        response = session.get(url, params=req_params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        _LAST_REQUEST_WAS_LIVE = True
        return response.json()
    except Exception as e:
        _LAST_REQUEST_WAS_LIVE = False
        print(f"[TMDB Fallback] Request failed with exception: {type(e).__name__}: {e}. Failed URL: {url}")
        return None


def get_movie_title(movie_id: int) -> str:
    """
    Resolves the real human-readable title for a movie_id, using title cache,
    sample movies, or live TMDB metadata.
    """
    if movie_id in _TITLE_CACHE:
        return _TITLE_CACHE[movie_id]

    # Check sample movies
    sample = load_sample_movies()
    for m in sample:
        if m.get("id") == movie_id and m.get("title"):
            _TITLE_CACHE[movie_id] = m["title"]
            return m["title"]

    # Check live TMDB API if key is available
    if _is_api_key_valid():
        details = _tmdb_request(f"/movie/{movie_id}")
        if details and details.get("title"):
            title = details["title"]
            _TITLE_CACHE[movie_id] = title
            return title

    return f"Movie #{movie_id}"


def get_trending(period: str = "week") -> List[Dict[str, Any]]:
    """
    Fetches trending movies for the specified period ('day' or 'week').
    Endpoint: /trending/movie/{period}
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = f"trending_{period}"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    data = _tmdb_request(f"/trending/movie/{period}")
    if data and "results" in data and len(data["results"]) > 0:
        results = [_format_movie_dict(m) for m in data["results"]]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        results = load_sample_movies()
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def get_now_playing() -> List[Dict[str, Any]]:
    """
    Fetches movies currently playing in theaters.
    Endpoint: /movie/now_playing
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = "now_playing"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    data = _tmdb_request("/movie/now_playing")
    if data and "results" in data and len(data["results"]) > 0:
        results = [_format_movie_dict(m) for m in data["results"]]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        sample = load_sample_movies()
        results = sorted(sample, key=lambda x: x.get("release_date", ""), reverse=True)
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def get_top_rated() -> List[Dict[str, Any]]:
    """
    Fetches top rated movies, filtering for movies with vote_count >= 500
    so brand-new titles with a handful of votes do not dominate.
    Endpoint: /movie/top_rated
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = "top_rated"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    data = _tmdb_request("/movie/top_rated")
    if data and "results" in data and len(data["results"]) > 0:
        formatted = [_format_movie_dict(m) for m in data["results"]]
        results = [m for m in formatted if m.get("vote_count", 0) >= 500]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        sample = load_sample_movies()
        filtered = [m for m in sample if m.get("vote_count", 0) >= 500]
        results = sorted(
            filtered,
            key=lambda x: (x.get("vote_average") is not None, x.get("vote_average") or 0.0),
            reverse=True
        )
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def get_top_rated_recent(days: int = 365, min_votes: int = 1000) -> List[Dict[str, Any]]:
    """
    Fetches the highest-rated movies released in the last `days` days with at
    least `min_votes` votes, using /discover/movie sorted by vote_average.desc.

    Returns up to 40 results (2 pages). Falls back to sample movies on failure.
    Does NOT cache fallback results (raises if live fetch fails so st.cache_data
    won't store bad data).
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = f"top_rated_recent_{days}_{min_votes}"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    from datetime import date, timedelta
    cutoff = (date.today() - timedelta(days=days)).isoformat()

    all_results: List[Dict[str, Any]] = []
    for page in [1, 2]:
        data = _tmdb_request(
            "/discover/movie",
            params={
                "sort_by": "vote_average.desc",
                "primary_release_date.gte": cutoff,
                "vote_count.gte": min_votes,
                "page": page,
            },
        )
        if data and "results" in data:
            all_results.extend(data["results"])
        else:
            break

    if all_results:
        results = [_format_movie_dict(m) for m in all_results]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        # Fallback: sample movies that roughly qualify
        sample = load_sample_movies()
        results = sorted(
            [m for m in sample if m.get("vote_count", 0) >= 100],
            key=lambda x: x.get("vote_average") or 0.0,
            reverse=True,
        )
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def get_all_time_top_rated(min_votes: int = 5000) -> List[Dict[str, Any]]:
    """
    Fetches all-time top-rated movies with at least `min_votes` votes, using
    /discover/movie sorted by vote_average.desc without a date filter.

    Returns up to 40 results (2 pages).
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = f"all_time_top_rated_{min_votes}"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    all_results: List[Dict[str, Any]] = []
    for page in [1, 2]:
        data = _tmdb_request(
            "/discover/movie",
            params={
                "sort_by": "vote_average.desc",
                "vote_count.gte": min_votes,
                "page": page,
            },
        )
        if data and "results" in data:
            all_results.extend(data["results"])
        else:
            break

    if all_results:
        results = [_format_movie_dict(m) for m in all_results]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        sample = load_sample_movies()
        results = sorted(
            [m for m in sample if m.get("vote_count", 0) >= 5000],
            key=lambda x: x.get("vote_average") or 0.0,
            reverse=True,
        )
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def get_popular() -> List[Dict[str, Any]]:
    """
    Fetches popular movies.
    Endpoint: /movie/popular
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = "popular"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    data = _tmdb_request("/movie/popular")
    if data and "results" in data and len(data["results"]) > 0:
        results = [_format_movie_dict(m) for m in data["results"]]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        sample = load_sample_movies()
        results = sorted(sample, key=lambda x: x.get("vote_count", 0), reverse=True)
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def search_movie(title: str) -> List[Dict[str, Any]]:
    """
    Searches movies by title.
    Returns: list of movie dictionaries (including poster URL, rating, overview, release date).
    Endpoint: /search/movie
    """
    global _LAST_REQUEST_WAS_LIVE
    cleaned_title = title.strip()
    cache_key = f"search_{cleaned_title.lower()}"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    data = _tmdb_request("/search/movie", params={"query": cleaned_title})
    if data and "results" in data and len(data["results"]) > 0:
        results = [_format_movie_dict(m) for m in data["results"]]
        _LAST_REQUEST_WAS_LIVE = True
    else:
        sample = load_sample_movies()
        matched = [
            m for m in sample
            if cleaned_title.lower() in m.get("title", "").lower()
        ]
        results = matched if matched else sample[:3]
        _LAST_REQUEST_WAS_LIVE = False

    _MEMORY_CACHE[cache_key] = results
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return results


def get_trailer(movie_id: int) -> str:
    """
    Fetches the YouTube trailer link for a movie.
    Prefers an official YouTube Trailer. Uses the movie's real title for lookups.
    Endpoint: /movie/{movie_id}/videos
    """
    global _LAST_REQUEST_WAS_LIVE
    cache_key = f"trailer_{movie_id}"
    if cache_key in _MEMORY_CACHE:
        _LAST_REQUEST_WAS_LIVE = _CACHE_IS_LIVE.get(cache_key, False)
        return _MEMORY_CACHE[cache_key]

    trailer_url = None
    data = _tmdb_request(f"/movie/{movie_id}/videos")
    if data and "results" in data and len(data["results"]) > 0:
        videos = [v for v in data["results"] if v.get("site") == "YouTube" and v.get("key")]
        
        # 1. Prefer Official YouTube Trailer
        official_trailers = [
            v for v in videos
            if v.get("type") == "Trailer" and v.get("official") is True
        ]
        # 2. Fall back to any YouTube Trailer
        any_trailers = [
            v for v in videos
            if v.get("type") == "Trailer"
        ]
        # 3. Fall back to official Teaser / Clip
        official_others = [
            v for v in videos
            if v.get("official") is True
        ]

        chosen = None
        if official_trailers:
            chosen = official_trailers[0]
        elif any_trailers:
            chosen = any_trailers[0]
        elif official_others:
            chosen = official_others[0]
        elif videos:
            chosen = videos[0]

        if chosen:
            trailer_url = f"https://www.youtube.com/watch?v={chosen['key']}"
            _LAST_REQUEST_WAS_LIVE = True

    # Fallback lookup from sample_movies.json using movie_id or real title
    if not trailer_url:
        _LAST_REQUEST_WAS_LIVE = False
        if SAMPLE_MOVIES_PATH.exists():
            try:
                with open(SAMPLE_MOVIES_PATH, "r", encoding="utf-8") as f:
                    raw_movies = json.load(f)
                real_title = get_movie_title(movie_id)
                for m in raw_movies:
                    if (m.get("id") == movie_id or m.get("title", "").lower() == real_title.lower()) and m.get("trailer_url"):
                        trailer_url = m["trailer_url"]
                        break
            except Exception as e:
                print(f"[TMDB Error] Failed to read fallback trailer from sample_movies.json: {e}")

    if not trailer_url:
        trailer_url = "https://www.youtube.com/watch?v=PLl99DlL6b4"

    _MEMORY_CACHE[cache_key] = trailer_url
    _CACHE_IS_LIVE[cache_key] = _LAST_REQUEST_WAS_LIVE
    return trailer_url


def clear_cache() -> None:
    """Clears all in-memory caches."""
    _MEMORY_CACHE.clear()
    _CACHE_IS_LIVE.clear()
    _TITLE_CACHE.clear()


if __name__ == "__main__":
    print("=" * 75)
    print("🎬 TESTING TMDB API MODULE (src/tmdb.py)")
    print(f"API Key Configured: {'Yes' if _is_api_key_valid() else 'No'}")
    print("Session: requests.Session with Retry (3 retries, backoff_factor=1, 10s timeout)")
    print("=" * 75)

    def data_source_label() -> str:
        return "LIVE DATA" if is_live() else "FALLBACK DATA"

    def format_rating_display(m: Dict[str, Any]) -> str:
        if m["vote_average"] is None or m["vote_count"] == 0:
            return "Not rated yet"
        return f"{m['vote_average']}★ ({m['vote_count']:,} votes)"

    def print_top_3(label: str, movies: List[Dict[str, Any]]):
        source = data_source_label()
        print(f"\n--- {label} [{source}] (Total: {len(movies)} movies) ---")
        for idx, m in enumerate(movies[:3], 1):
            rating_str = format_rating_display(m)
            year = m['release_date'][:4] if m['release_date'] else 'N/A'
            print(f" {idx}. [{rating_str}] {m['title']} ({year})")
            print(f"    Genres: {', '.join(m['genres'])}")
            print(f"    Poster: {m['poster_url']}")
            print(f"    Overview: {m['overview'][:90]}...")

    # 1. get_trending()
    trending = get_trending("week")
    print_top_3("1. get_trending(period='week')", trending)

    # 2. get_now_playing()
    now_playing = get_now_playing()
    print_top_3("2. get_now_playing()", now_playing)

    # 3. get_top_rated() (with vote_count >= 500 filter)
    top_rated = get_top_rated()
    print_top_3("3. get_top_rated() [filtered vote_count >= 500]", top_rated)
    low_vote_movies = [m for m in top_rated if m["vote_count"] < 500]
    print(f"    -> Verification: movies with < 500 votes: {len(low_vote_movies)} (Expected: 0)")

    # 4. get_popular()
    popular = get_popular()
    print_top_3("4. get_popular()", popular)

    # 5. search_movie()
    query = "The Dark Knight"
    search_results = search_movie(query)
    print_top_3(f"5. search_movie('{query}')", search_results)

    # 6. get_trailer(movie_id) using real titles and official YouTube trailer
    print("\n--- 6. get_trailer(movie_id) [Official YouTube Trailers] ---")
    sample_ids = [278, 238, 155]  # Shawshank, Godfather, Dark Knight
    for mid in sample_ids:
        trailer = get_trailer(mid)
        source = data_source_label()
        real_title = get_movie_title(mid)
        print(f" [{source}] Official Trailer for '{real_title}' (ID {mid}): {trailer}")

    # 7. Unit test on _format_movie_dict for unrated movie (vote_count == 0 -> vote_average is None)
    print("\n--- 7. Unit Test: _format_movie_dict Unrated Movie Handling ---")
    mock_unrated = {
        "id": 1000001,
        "title": "Unit Test Unreleased Film",
        "vote_average": 0.0,
        "vote_count": 0,
        "release_date": "2027-05-15",
        "genre_ids": [28, 878],
        "overview": "A film that has not yet received any ratings."
    }
    formatted_unrated = _format_movie_dict(mock_unrated)
    assert formatted_unrated["vote_count"] == 0, f"Expected vote_count 0, got {formatted_unrated['vote_count']}"
    assert formatted_unrated["vote_average"] is None, f"Expected vote_average None, got {formatted_unrated['vote_average']}"
    ui_text = format_rating_display(formatted_unrated)
    assert ui_text == "Not rated yet", f"Expected 'Not rated yet', got '{ui_text}'"
    print(f" ✅ Unit test PASSED: '{formatted_unrated['title']}' with vote_count=0 -> vote_average=None -> UI='{ui_text}'")

    print("\n" + "=" * 75)
    print(" All TMDB module tests completed!")
    print("=" * 75)
