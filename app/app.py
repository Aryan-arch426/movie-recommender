"""
CineMatch — single-page, Netflix/IMDb-style movie discovery app.

Layout (top to bottom):
  1. Top bar: logo + search + live/sample badge
  2. Hero banner: #1 trending movie
  3. Trending This Week row
  4. Now in Theaters row
  5. Top Rated Right Now (last 12 months, ≥1 000 votes) + All-Time Top Rated row
  6. People Like You Watched (collaborative filtering on MovieLens)
  7. New here? Rate 5 movies (cold-start)
  8. Footer
"""

import os
import sys
import random
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import tmdb as _tmdb
from data_loader import load_ratings, load_movies, build_user_item_matrix

# ── Streamlit page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS — dark cinema theme ────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── base ── */
    html, body, [data-testid="stAppViewContainer"] {
        background: #0d0d0d;
        color: #e8e8e8;
        font-family: 'Segoe UI', system-ui, sans-serif;
    }
    [data-testid="stSidebar"] { display: none; }
    [data-testid="collapsedControl"] { display: none; }
    header[data-testid="stHeader"] { display: none; }
    .block-container { padding: 0 2rem 2rem 2rem !important; max-width: 100% !important; }

    /* ── top bar ── */
    .topbar {
        display: flex; align-items: center; gap: 1.2rem;
        padding: 0.9rem 2rem;
        background: linear-gradient(180deg,#111 70%,transparent);
        position: sticky; top: 0; z-index: 100;
    }
    .topbar-logo {
        font-size: 1.7rem; font-weight: 800; letter-spacing: -1px;
        color: #e50914; white-space: nowrap; flex-shrink: 0;
    }
    .badge-live   { background:#16a34a; color:#fff; border-radius:6px; padding:3px 9px; font-size:0.72rem; font-weight:700; }
    .badge-sample { background:#b45309; color:#fff; border-radius:6px; padding:3px 9px; font-size:0.72rem; font-weight:700; }

    /* ── hero ── */
    .hero {
        position: relative; overflow: hidden; border-radius: 14px;
        margin-bottom: 2rem; min-height: 380px;
        background: linear-gradient(135deg,#1a1a2e 0%,#16213e 60%,#0f3460 100%);
        display: flex; align-items: flex-end;
    }
    .hero-bg {
        position: absolute; inset: 0; width: 100%; height: 100%;
        object-fit: cover; opacity: 0.35; border-radius: 14px;
    }
    .hero-overlay {
        position: absolute; inset: 0;
        background: linear-gradient(90deg,rgba(0,0,0,.85) 0%,rgba(0,0,0,.2) 100%);
        border-radius: 14px;
    }
    .hero-content {
        position: relative; z-index: 2; padding: 2.5rem;
        max-width: 55%;
    }
    .hero-title { font-size: 2.4rem; font-weight: 800; margin-bottom: .4rem; line-height:1.15; }
    .hero-meta  { font-size: .9rem; color: #aaa; margin-bottom: .8rem; }
    .hero-overview { font-size: 1rem; line-height: 1.6; color: #ccc; margin-bottom: 1.2rem; }
    .hero-rating { font-size: 1.1rem; color: #f5c518; font-weight: 700; }

    /* ── section heading ── */
    .section-heading {
        font-size: 1.3rem; font-weight: 700; margin: 1.6rem 0 .8rem;
        border-left: 4px solid #e50914; padding-left: .6rem;
    }

    /* ── movie card ── */
    .movie-card {
        background: #1a1a1a; border-radius: 10px; overflow: hidden;
        transition: transform .2s, box-shadow .2s;
        cursor: pointer;
    }
    .movie-card:hover { transform: scale(1.04); box-shadow: 0 8px 32px rgba(229,9,20,.35); }
    .movie-card img {
        width: 100%; aspect-ratio: 2/3; object-fit: cover;
        display: block;
    }
    .card-body { padding: .55rem .6rem .6rem; }
    .card-title { font-size: .82rem; font-weight: 600; margin-bottom: .25rem;
                  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .card-meta  { font-size: .73rem; color: #aaa; }
    .card-rating{ color: #f5c518; font-weight: 700; }
    .card-votes { color: #888; font-size:.68rem; }
    .not-rated  { color: #666; font-size: .68rem; font-style: italic; }

    /* ── similar user banner ── */
    .sim-line { font-size:.8rem; color:#9ca3af; margin-top:.25rem; }

    /* ── scrollable row ── */
    .scroll-row {
        display: flex; gap: .9rem; overflow-x: auto; padding-bottom: .4rem;
    }
    .scroll-row::-webkit-scrollbar { height: 5px; }
    .scroll-row::-webkit-scrollbar-track { background: #111; }
    .scroll-row::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }

    /* ── cold-start picker ── */
    .rate-card {
        background:#1f1f1f; border-radius:10px; padding:.7rem;
        text-align:center;
    }

    /* ── footer ── */
    .footer {
        text-align: center; color: #444; font-size: .78rem;
        padding: 2.5rem 0 1rem;
        border-top: 1px solid #1f1f1f;
        margin-top: 3rem;
    }

    /* hide default streamlit image caption overflow */
    [data-testid="stImage"] > div { overflow: hidden; border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLACEHOLDER_POSTER = "https://via.placeholder.com/300x450/1a1a1a/666?text=No+Poster"

# ══════════════════════════════════════════════════════════════════════════════
# Data loading — cached with st.cache_resource / st.cache_data
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_svd_model():
    """Load the pre-trained SVD model (cached for the session)."""
    model_path = PROJECT_ROOT / "models" / "svd_model.pkl"
    if not model_path.exists():
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_ml_data():
    """Load MovieLens ratings + movies and build the user-item matrix (cached)."""
    os.environ["SURPRISE_DATA_FOLDER"] = str(PROJECT_ROOT / ".surprise_data")
    ratings_df = load_ratings()
    movies_df  = load_movies()
    uim = build_user_item_matrix(ratings_df, fill_value=0.0)
    return ratings_df, movies_df, uim


# TMDB helpers — cache successful live responses only (ttl=30 min).
# If a function returns None / empty list it means it failed — Streamlit will
# NOT cache None results when allow_output_mutation semantics apply, but to be
# explicit we raise inside the helper so st.cache_data skips caching.

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_trending():
    movies = _tmdb.get_trending("week")
    if not movies:
        raise RuntimeError("TMDB trending fetch failed")
    return movies

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_now_playing():
    movies = _tmdb.get_now_playing()
    if not movies:
        raise RuntimeError("TMDB now_playing fetch failed")
    return movies

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_top_rated_recent():
    movies = _tmdb.get_top_rated_recent(days=365, min_votes=1000)
    if not movies:
        raise RuntimeError("TMDB top_rated_recent fetch failed")
    return movies

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_all_time_top():
    movies = _tmdb.get_all_time_top_rated(min_votes=5000)
    if not movies:
        raise RuntimeError("TMDB all_time_top fetch failed")
    return movies

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_search(query: str):
    if not query.strip():
        return []
    results = _tmdb.search_movie(query.strip())
    return results or []

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_trailer(movie_id: int):
    return _tmdb.get_trailer(movie_id)

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_poster_by_title(title: str) -> str:
    """Search TMDB for a poster URL given a movie title (for ML recs)."""
    results = _tmdb.search_movie(title)
    if results:
        return results[0].get("poster_url") or PLACEHOLDER_POSTER
    return PLACEHOLDER_POSTER


# ══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ══════════════════════════════════════════════════════════════════════════════

def star_str(vote_avg) -> str:
    """Format a vote average as a star string."""
    if vote_avg is None:
        return "Not rated yet"
    filled = int(round(vote_avg / 2))
    return "★" * filled + "☆" * (5 - filled) + f"  {vote_avg:.1f}"


def votes_str(vote_count: int) -> str:
    if vote_count >= 1_000_000:
        return f"{vote_count/1_000_000:.1f}M votes"
    if vote_count >= 1_000:
        return f"{vote_count/1_000:.1f}K votes"
    return f"{vote_count} votes"


def year_of(release_date: str) -> str:
    if release_date and len(release_date) >= 4:
        return release_date[:4]
    return "N/A"


def safe_fetch(fn, *args, fallback=None, **kwargs):
    """Call a cached TMDB fetch; return fallback on any exception."""
    try:
        return fn(*args, **kwargs)
    except Exception:
        return fallback if fallback is not None else []


# ══════════════════════════════════════════════════════════════════════════════
# UI components
# ══════════════════════════════════════════════════════════════════════════════

def render_movie_row(movies: list, key_prefix: str, max_cols: int = 8, show_sim_line: bool = False):
    """
    Render a horizontal grid of poster cards (up to max_cols).
    Each card: poster image, title, year · genres, rating (stars), vote count.
    Uses Streamlit columns laid out side-by-side.
    `show_sim_line` toggles the "Watched by X of 30 similar viewers" line
    expected on cards that carry a 'sim_count' and 'avg_rating' key.
    """
    display = movies[:max_cols]
    if not display:
        st.caption("No movies to display.")
        return

    cols = st.columns(len(display), gap="small")
    for i, movie in enumerate(display):
        with cols[i]:
            poster = movie.get("poster_url") or PLACEHOLDER_POSTER
            # Use HTML for the card to get hover effects from CSS
            genres = ", ".join(movie.get("genres", [])[:2]) or "—"
            yr = year_of(movie.get("release_date", ""))
            rating = movie.get("vote_average")
            vc = movie.get("vote_count", 0)
            rating_html = (
                f'<span class="card-rating">{star_str(rating)}</span>'
                if rating is not None
                else '<span class="not-rated">Not rated yet</span>'
            )
            votes_html = (
                f'<div class="card-votes">Loved by {votes_str(vc)}</div>'
                if vc > 0
                else ""
            )
            sim_html = ""
            if show_sim_line and "sim_count" in movie:
                sim_html = f'<div class="sim-line">Watched by {movie["sim_count"]} of 30 similar viewers · avg {movie.get("avg_rating", 0):.1f}★</div>'

            title = movie.get("title", "Unknown")
            st.markdown(
                f"""
                <div class="movie-card">
                  <img src="{poster}" alt="{title}" loading="lazy"
                       onerror="this.src='{PLACEHOLDER_POSTER}'" />
                  <div class="card-body">
                    <div class="card-title" title="{title}">{title}</div>
                    <div class="card-meta">{yr} · {genres}</div>
                    {rating_html}
                    {votes_html}
                    {sim_html}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Trailer button (small, under the card)
            mid = movie.get("id")
            if mid:
                trailer_url = safe_fetch(fetch_trailer, mid, fallback="")
                if trailer_url:
                    st.link_button("▶ Trailer", trailer_url, width="stretch")


def render_hero(movie: dict):
    """Render the full-width hero banner for the #1 trending movie."""
    if not movie:
        return
    poster  = movie.get("poster_url") or PLACEHOLDER_POSTER
    title   = movie.get("title", "Unknown")
    yr      = year_of(movie.get("release_date", ""))
    genres  = ", ".join(movie.get("genres", [])[:3]) or "—"
    rating  = movie.get("vote_average")
    vc      = movie.get("vote_count", 0)
    overview = (movie.get("overview") or "")[:220]
    if len(movie.get("overview", "")) > 220:
        overview += "…"

    rating_line = star_str(rating)
    vote_line   = f"  ({votes_str(vc)})" if vc else ""

    st.markdown(
        f"""
        <div class="hero">
          <img class="hero-bg" src="{poster}"
               onerror="this.style.display='none'" alt="" />
          <div class="hero-overlay"></div>
          <div class="hero-content">
            <div class="hero-title">{title}</div>
            <div class="hero-meta">{yr} &nbsp;·&nbsp; {genres}</div>
            <div class="hero-overview">{overview}</div>
            <div class="hero-rating">{rating_line}{vote_line}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Trailer button (native Streamlit so it's clickable)
    mid = movie.get("id")
    if mid:
        trailer_url = safe_fetch(fetch_trailer, mid, fallback="")
        if trailer_url:
            st.link_button("🎬 Watch Trailer", trailer_url)


# ══════════════════════════════════════════════════════════════════════════════
# Collaborative filtering helpers (MovieLens)
# ══════════════════════════════════════════════════════════════════════════════

def cosine_sim_users(uim: pd.DataFrame, target_user: int, top_n: int = 30, min_common: int = 5) -> list:
    """
    Find the `top_n` most similar users to `target_user` using cosine similarity
    on the user-item rating matrix. Only considers users who rated at least
    `min_common` of the same movies as the target user.
    Returns list of user_ids (excluding target).
    """
    if target_user not in uim.index:
        return []

    target_vec = uim.loc[target_user].values.astype(float)
    # Mask: only movies that the target user actually rated
    target_rated_mask = target_vec > 0
    n_target = target_rated_mask.sum()
    if n_target == 0:
        return []

    sims = []
    for uid in uim.index:
        if uid == target_user:
            continue
        other_vec = uim.loc[uid].values.astype(float)
        # Count common ratings
        common_mask = target_rated_mask & (other_vec > 0)
        if common_mask.sum() < min_common:
            continue
        # Cosine similarity
        dot = np.dot(target_vec, other_vec)
        norm_t = np.linalg.norm(target_vec)
        norm_o = np.linalg.norm(other_vec)
        if norm_t == 0 or norm_o == 0:
            continue
        sim = dot / (norm_t * norm_o)
        sims.append((uid, sim))

    sims.sort(key=lambda x: x[1], reverse=True)
    return [uid for uid, _ in sims[:top_n]]


@st.cache_data(ttl=600, show_spinner=False)
def get_people_like_you(target_user: int, n_recs: int = 10):
    """
    Returns two lists:
      recs   — top N movies similar users liked but target has NOT seen
               Each dict has: title, genres, release_date, sim_count, avg_rating
               plus poster_url fetched from TMDB.
      popular — top N globally popular movies (most 4+ ratings, all users)
    """
    ratings_df, movies_df, uim = load_ml_data()

    # ── 1. Similar users ──────────────────────────────────────────────────────
    similar_users = cosine_sim_users(uim, target_user, top_n=30, min_common=5)
    if not similar_users:
        similar_users = []

    # ── 2. Movies rated ≥4 by similar users, not seen by target ──────────────
    seen_items = set(ratings_df[ratings_df["user_id"] == target_user]["item_id"])

    if similar_users:
        sim_ratings = ratings_df[
            ratings_df["user_id"].isin(similar_users) &
            (ratings_df["rating"] >= 4) &
            ~ratings_df["item_id"].isin(seen_items)
        ]
        agg = sim_ratings.groupby("item_id").agg(
            sim_count=("user_id", "nunique"),
            avg_rating=("rating", "mean")
        ).reset_index()
        agg = agg[agg["sim_count"] >= 2]
        agg = agg.sort_values(["sim_count", "avg_rating"], ascending=False).head(n_recs)
    else:
        agg = pd.DataFrame(columns=["item_id", "sim_count", "avg_rating"])

    # ── 3. Merge with movie metadata ──────────────────────────────────────────
    movie_map = dict(zip(movies_df["movie_id"], movies_df["movie_title"]))
    # Build genre list per movie
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western",
    ]

    def get_genres(mid):
        row = movies_df[movies_df["movie_id"] == mid]
        if row.empty:
            return []
        return [g for g in genre_cols if row.iloc[0].get(g, 0) == 1]

    recs = []
    for _, row in agg.iterrows():
        mid = int(row["item_id"])
        title = movie_map.get(mid, f"Movie #{mid}")
        # Clean up year from title like "Toy Story (1995)" → "Toy Story"
        clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
        poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
        recs.append({
            "id": mid,
            "title": title,
            "clean_title": clean_title,
            "genres": get_genres(mid),
            "release_date": "",
            "poster_url": poster,
            "vote_average": round(float(row["avg_rating"]), 1),
            "vote_count": int(row["sim_count"]),
            "sim_count": int(row["sim_count"]),
            "avg_rating": round(float(row["avg_rating"]), 1),
        })

    # ── 4. Global popularity: movies with most 4+ ratings ────────────────────
    pop = (
        ratings_df[ratings_df["rating"] >= 4]
        .groupby("item_id")
        .agg(pop_count=("rating", "count"), pop_avg=("rating", "mean"))
        .reset_index()
        .sort_values(["pop_count", "pop_avg"], ascending=False)
        .head(n_recs)
    )
    popular = []
    for _, row in pop.iterrows():
        mid = int(row["item_id"])
        title = movie_map.get(mid, f"Movie #{mid}")
        clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
        poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
        popular.append({
            "id": mid,
            "title": title,
            "clean_title": clean_title,
            "genres": get_genres(mid),
            "release_date": "",
            "poster_url": poster,
            "vote_average": round(float(row["pop_avg"]), 1),
            "vote_count": int(row["pop_count"]),
        })

    return recs, popular


@st.cache_data(ttl=600, show_spinner=False)
def get_svd_picks(target_user: int, n: int = 8):
    """Return top-N SVD predicted ratings for the target user."""
    model = load_svd_model()
    if model is None:
        return []

    ratings_df, movies_df, _ = load_ml_data()
    seen_items = set(ratings_df[ratings_df["user_id"] == target_user]["item_id"])
    all_items  = movies_df["movie_id"].unique()
    unseen     = [m for m in all_items if m not in seen_items]

    preds = []
    for mid in unseen:
        try:
            pred = model.predict(target_user, mid)
            preds.append((mid, pred.est))
        except Exception:
            pass

    preds.sort(key=lambda x: x[1], reverse=True)
    movie_map = dict(zip(movies_df["movie_id"], movies_df["movie_title"]))

    result = []
    for mid, est in preds[:n]:
        title = movie_map.get(mid, f"Movie #{mid}")
        clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
        poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
        result.append({
            "id": mid, "title": title, "clean_title": clean_title,
            "poster_url": poster, "genres": [],
            "vote_average": round(est, 2), "vote_count": 0,
            "release_date": "",
        })
    return result


@st.cache_data(ttl=600, show_spinner=False)
def get_user_favorites(user_id: int, n: int = 6):
    """Return the user's highest-rated movies (≥4 stars) with posters."""
    ratings_df, movies_df, _ = load_ml_data()
    fav = (
        ratings_df[(ratings_df["user_id"] == user_id) & (ratings_df["rating"] >= 4)]
        .sort_values("rating", ascending=False)
        .head(n)
    )
    movie_map = dict(zip(movies_df["movie_id"], movies_df["movie_title"]))
    result = []
    for _, row in fav.iterrows():
        mid = int(row["item_id"])
        title = movie_map.get(mid, f"Movie #{mid}")
        clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
        poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
        result.append({
            "id": mid, "title": title, "clean_title": clean_title,
            "poster_url": poster, "genres": [],
            "vote_average": float(row["rating"]), "vote_count": 0,
            "release_date": "",
        })
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Cold-start: recommend based on rated sample movies
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=1800, show_spinner=False)
def get_cold_start_candidates(n: int = 20):
    """
    Returns a sample of well-known MovieLens movies for cold-start rating,
    enriched with TMDB poster info.
    """
    ratings_df, movies_df, _ = load_ml_data()
    # Pick the N most-rated movies as good candidates
    top_items = (
        ratings_df.groupby("item_id")["rating"]
        .count()
        .sort_values(ascending=False)
        .head(50)
        .index.tolist()
    )
    sample_items = random.sample(top_items, min(n, len(top_items)))
    movie_map = dict(zip(movies_df["movie_id"], movies_df["movie_title"]))

    result = []
    for mid in sample_items:
        title = movie_map.get(mid, f"Movie #{mid}")
        clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
        poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
        result.append({
            "id": mid, "title": title, "clean_title": clean_title,
            "poster_url": poster, "genres": [], "vote_average": None, "vote_count": 0,
            "release_date": "",
        })
    return result


def get_cold_start_recs(rated_dict: dict, n: int = 8):
    """
    Given {movie_id: user_rating}, find users whose preferences are most
    similar and return movies they loved that the new user hasn't seen.
    Falls back to global popularity if no similar users are found.
    """
    ratings_df, movies_df, uim = load_ml_data()
    if not rated_dict:
        # Fallback: global popularity
        pop = (
            ratings_df[ratings_df["rating"] >= 4]
            .groupby("item_id")["rating"]
            .count()
            .sort_values(ascending=False)
            .head(n)
        )
        movie_map = dict(zip(movies_df["movie_id"], movies_df["movie_title"]))
        result = []
        for mid, cnt in pop.items():
            title = movie_map.get(mid, f"Movie #{mid}")
            clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
            poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
            result.append({
                "id": int(mid), "title": title, "clean_title": clean_title,
                "poster_url": poster, "genres": [], "vote_average": None, "vote_count": int(cnt),
                "release_date": "",
            })
        return result

    # Find real users whose ratings for the same movies are most similar
    seen_ids = set(rated_dict.keys())
    sims = []
    for uid in uim.index:
        u_vec = uim.loc[uid]
        # Count overlap
        overlap = {mid: u_vec.get(mid, 0) for mid in seen_ids if u_vec.get(mid, 0) > 0}
        if len(overlap) < 2:
            continue
        new_v  = np.array([rated_dict.get(m, 0) for m in overlap])
        real_v = np.array([overlap[m] for m in overlap])
        nn = np.linalg.norm(new_v) * np.linalg.norm(real_v)
        if nn == 0:
            continue
        sim = np.dot(new_v, real_v) / nn
        sims.append((uid, sim))

    if not sims:
        return get_cold_start_recs({}, n)

    sims.sort(key=lambda x: x[1], reverse=True)
    top_users = [u for u, _ in sims[:20]]

    recs_agg = (
        ratings_df[
            ratings_df["user_id"].isin(top_users) &
            (ratings_df["rating"] >= 4) &
            ~ratings_df["item_id"].isin(seen_ids)
        ]
        .groupby("item_id").agg(cnt=("rating", "count"), avg=("rating", "mean"))
        .sort_values(["cnt", "avg"], ascending=False)
        .head(n)
        .reset_index()
    )

    movie_map = dict(zip(movies_df["movie_id"], movies_df["movie_title"]))
    result = []
    for _, row in recs_agg.iterrows():
        mid = int(row["item_id"])
        title = movie_map.get(mid, f"Movie #{mid}")
        clean_title = title.rsplit(" (", 1)[0] if " (" in title else title
        poster = safe_fetch(fetch_poster_by_title, clean_title, fallback=PLACEHOLDER_POSTER)
        result.append({
            "id": mid, "title": title, "clean_title": clean_title,
            "poster_url": poster, "genres": [],
            "vote_average": round(float(row["avg"]), 1), "vote_count": int(row["cnt"]),
            "release_date": "",
        })
    return result


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP RENDER
# ══════════════════════════════════════════════════════════════════════════════

# ── Pre-load all TMDB data at startup ─────────────────────────────────────────
trending_movies  = safe_fetch(fetch_trending,         fallback=[])
now_playing      = safe_fetch(fetch_now_playing,      fallback=[])
top_recent       = safe_fetch(fetch_top_rated_recent, fallback=[])
all_time_top     = safe_fetch(fetch_all_time_top,     fallback=[])

# Determine data source for badge
is_live_data = _tmdb.is_live()
badge_html = (
    '<span class="badge-live">● Live</span>'
    if is_live_data
    else '<span class="badge-sample">◌ Sample data</span>'
)

# ── 1. TOP BAR ─────────────────────────────────────────────────────────────────
st.markdown(
    f'<div class="topbar"><span class="topbar-logo">🎬 CineMatch</span>{badge_html}</div>',
    unsafe_allow_html=True,
)

# Search bar — full width via Streamlit native input
search_query = st.text_input(
    label="Search movies",
    placeholder="🔍  Search movies…",
    label_visibility="collapsed",
    key="global_search",
)

# ── SEARCH RESULTS (shown only when query is non-empty) ───────────────────────
if search_query.strip():
    search_results = safe_fetch(fetch_search, search_query.strip(), fallback=[])
    if search_results:
        st.markdown('<div class="section-heading">Search Results</div>', unsafe_allow_html=True)
        # Show top result in an expanded card
        top_hit = search_results[0]
        c1, c2 = st.columns([1, 3], gap="medium")
        with c1:
            st.image(top_hit.get("poster_url") or PLACEHOLDER_POSTER, width="stretch")
        with c2:
            yr = year_of(top_hit.get("release_date", ""))
            genres = ", ".join(top_hit.get("genres", []))
            rating = top_hit.get("vote_average")
            vc     = top_hit.get("vote_count", 0)
            st.markdown(f"### {top_hit.get('title', 'Unknown')} ({yr})")
            st.markdown(f"**Genres:** {genres or '—'}")
            rating_txt = star_str(rating)
            if vc:
                rating_txt += f"  ·  {votes_str(vc)}"
            st.markdown(f"**Rating:** {rating_txt}")
            overview = top_hit.get("overview", "")
            if overview:
                st.markdown(overview[:400] + ("…" if len(overview) > 400 else ""))
            mid = top_hit.get("id")
            if mid:
                trailer_url = safe_fetch(fetch_trailer, mid, fallback="")
                if trailer_url:
                    st.link_button("▶ Watch Trailer", trailer_url)

        # Similar movies row (remaining results)
        if len(search_results) > 1:
            st.markdown('<div class="section-heading">Similar Movies</div>', unsafe_allow_html=True)
            render_movie_row(search_results[1:], key_prefix="search_similar", max_cols=7)
    else:
        st.info("No results found. Try a different title.")
    # Don't render the rest of the page while searching
    st.markdown('<div class="footer">Data: MovieLens 100k and TMDB</div>', unsafe_allow_html=True)
    st.stop()

# ── 2. HERO BANNER ────────────────────────────────────────────────────────────
if trending_movies:
    render_hero(trending_movies[0])

# ── 3. TRENDING THIS WEEK ─────────────────────────────────────────────────────
st.markdown('<div class="section-heading">🔥 Trending This Week</div>', unsafe_allow_html=True)
render_movie_row(trending_movies[1:] if len(trending_movies) > 1 else trending_movies,
                 key_prefix="trending", max_cols=8)

# ── 4. NOW IN THEATERS ───────────────────────────────────────────────────────
st.markdown('<div class="section-heading">🎭 Now in Theaters</div>', unsafe_allow_html=True)
render_movie_row(now_playing, key_prefix="now_playing", max_cols=8)

# ── 5. TOP RATED RIGHT NOW + ALL-TIME TOP RATED ───────────────────────────────
st.markdown('<div class="section-heading">⭐ Top Rated Right Now  <small style="font-weight:400;font-size:.85rem;color:#888;">(last 12 months · ≥1,000 votes)</small></div>', unsafe_allow_html=True)
render_movie_row(top_recent, key_prefix="top_recent", max_cols=8)

st.markdown('<div class="section-heading">🏆 All-Time Top Rated  <small style="font-weight:400;font-size:.85rem;color:#888;">(≥5,000 votes)</small></div>', unsafe_allow_html=True)
render_movie_row(all_time_top, key_prefix="all_time", max_cols=8)

# ── 6. PEOPLE LIKE YOU WATCHED ───────────────────────────────────────────────
st.markdown('<div class="section-heading">👥 People Like You Watched</div>', unsafe_allow_html=True)

col_uid, col_n = st.columns([2, 1], gap="small")
with col_uid:
    target_user = st.number_input(
        "Viewing as User #", min_value=1, max_value=943, value=1, step=1,
        key="collab_user_id",
    )
with col_n:
    n_recs = st.slider("Recommendations", min_value=4, max_value=16, value=8, step=2,
                       key="collab_n")

target_user = int(target_user)

with st.spinner("Finding your tribe…"):
    sim_recs, popular_recs = get_people_like_you(target_user, n_recs)

# User favorites strip
user_favs = get_user_favorites(target_user, n=6)
if user_favs:
    st.caption(f"User #{target_user}'s favorites:")
    render_movie_row(user_favs, key_prefix="user_favs", max_cols=6)

# Similarity-based recs
if sim_recs:
    st.caption("Movies your similar viewers loved:")
    render_movie_row(sim_recs, key_prefix="sim_recs", max_cols=n_recs, show_sim_line=True)
else:
    st.caption("Not enough overlap to find similar users — showing globally popular movies instead.")
    render_movie_row(popular_recs, key_prefix="fallback_pop", max_cols=n_recs)

# Global popularity row
st.markdown('<div class="section-heading" style="font-size:1rem;">📊 Most Watched by Everyone</div>', unsafe_allow_html=True)
render_movie_row(popular_recs, key_prefix="global_pop", max_cols=8)

# SVD picks — small sub-section
with st.expander("🤖 Our Model's Picks (SVD predicted ratings)", expanded=False):
    svd_picks = get_svd_picks(target_user, n=8)
    if svd_picks:
        render_movie_row(svd_picks, key_prefix="svd_picks", max_cols=8)
    else:
        st.caption("SVD model not available.")

# ── 7. COLD-START — NEW USER ─────────────────────────────────────────────────
st.markdown('<div class="section-heading">🆕 New Here? Rate 5 Movies</div>', unsafe_allow_html=True)
st.caption("Pick a few movies you've seen and rate them — we'll instantly recommend what to watch next.")

# Session state to persist ratings across reruns
if "cold_rated" not in st.session_state:
    st.session_state.cold_rated = {}
if "cold_candidates" not in st.session_state:
    st.session_state.cold_candidates = get_cold_start_candidates(20)

candidates = st.session_state.cold_candidates

# Display up to 5 unrated candidates as pick-and-rate cards
to_rate = [m for m in candidates if m["id"] not in st.session_state.cold_rated][:5]

if to_rate:
    rate_cols = st.columns(len(to_rate), gap="small")
    for i, movie in enumerate(to_rate):
        with rate_cols[i]:
            st.image(movie.get("poster_url") or PLACEHOLDER_POSTER, width="stretch")
            st.caption(movie["title"])
            stars = st.select_slider(
                f"Rate",
                options=[1, 2, 3, 4, 5],
                value=3,
                key=f"rate_{movie['id']}",
                label_visibility="collapsed",
            )
            if st.button("Add rating", key=f"add_{movie['id']}", width="stretch"):
                st.session_state.cold_rated[movie["id"]] = stars
                st.rerun()

# Show recommendations if any rated
rated_dict = st.session_state.cold_rated
already_rated_count = len(rated_dict)

if already_rated_count > 0:
    st.success(f"You rated {already_rated_count} movie(s). Here are your recommendations:")
    cold_recs = get_cold_start_recs(rated_dict, n=8)
    render_movie_row(cold_recs, key_prefix="cold_recs", max_cols=8)

# Skip option
skip_col, reset_col = st.columns([2, 1])
with skip_col:
    if st.button("⏭️ Skip — show me popular consensus hits", width="stretch"):
        st.markdown('<div class="section-heading">🌍 Popular Consensus Hits</div>', unsafe_allow_html=True)
        render_movie_row(popular_recs, key_prefix="skip_pop", max_cols=8)
with reset_col:
    if st.button("🔄 Reset ratings", width="content"):
        st.session_state.cold_rated = {}
        st.session_state.cold_candidates = get_cold_start_candidates(20)
        st.rerun()

# ── 8. FOOTER ─────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">Data: MovieLens 100k and TMDB</div>',
    unsafe_allow_html=True,
)
