"""
CineMatch — FastAPI backend.

Serves ML recommendations (collaborative filtering + SVD) from MovieLens data
and the pre-trained SVD model, plus a static index.html frontend.

Run:
    .venv\Scripts\uvicorn.exe app.server:app --port 8000 --reload
"""

import os
import sys
import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Project paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ["SURPRISE_DATA_FOLDER"] = str(PROJECT_ROOT / ".surprise_data")

from data_loader import load_ratings, load_movies, build_user_item_matrix

# ── App init ──────────────────────────────────────────────────────────────────
app = FastAPI(title="CineMatch API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── One-time data loading at startup ─────────────────────────────────────────
print("[CineMatch] Loading MovieLens data…", flush=True)
_ratings_df  = load_ratings()
_movies_df   = load_movies()
_uim         = build_user_item_matrix(_ratings_df, fill_value=0.0)
_movie_map   = dict(zip(_movies_df["movie_id"], _movies_df["movie_title"]))
print(f"[CineMatch] Loaded {len(_ratings_df):,} ratings · {len(_movies_df):,} movies · {_uim.shape} UIM", flush=True)

_genre_cols = [
    "unknown", "Action", "Adventure", "Animation", "Children's",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western",
]

# Pre-compute genre lists for all movies
_movie_genres: Dict[int, List[str]] = {}
for _, row in _movies_df.iterrows():
    mid = int(row["movie_id"])
    _movie_genres[mid] = [g for g in _genre_cols if row.get(g, 0) == 1]

# Load SVD model
_svd_model = None
_model_path = PROJECT_ROOT / "models" / "svd_model.pkl"
if _model_path.exists():
    with open(_model_path, "rb") as f:
        _svd_model = pickle.load(f)
    print("[CineMatch] SVD model loaded.", flush=True)
else:
    print("[CineMatch] SVD model NOT found — /api/svd will return [].", flush=True)

# Pre-compute global popularity (movies with most 4+ ratings)
_pop_df = (
    _ratings_df[_ratings_df["rating"] >= 4]
    .groupby("item_id")
    .agg(pop_count=("rating", "count"), pop_avg=("rating", "mean"))
    .reset_index()
    .sort_values(["pop_count", "pop_avg"], ascending=False)
)
_top_items_pool = (
    _ratings_df.groupby("item_id")["rating"].count()
    .sort_values(ascending=False)
    .head(100)
    .index.tolist()
)

# ── Helper functions ───────────────────────────────────────────────────────────

def _fmt(movie_id: int, extra: dict | None = None) -> dict:
    """Build a minimal movie dict from MovieLens data."""
    title = _movie_map.get(movie_id, f"Movie #{movie_id}")
    clean = title.rsplit(" (", 1)[0] if " (" in title else title
    out = {
        "id": movie_id,
        "title": title,
        "clean_title": clean,
        "genres": _movie_genres.get(movie_id, []),
    }
    if extra:
        out.update(extra)
    return out


def _cosine_similar_users(target_user: int, top_n: int = 30, min_common: int = 5) -> List[int]:
    """Return top_n most cosine-similar users to target_user (UIM rows)."""
    if target_user not in _uim.index:
        return []
    tv = _uim.loc[target_user].values.astype(float)
    rated_mask = tv > 0
    if rated_mask.sum() == 0:
        return []
    norm_t = np.linalg.norm(tv)
    sims = []
    for uid in _uim.index:
        if uid == target_user:
            continue
        ov = _uim.loc[uid].values.astype(float)
        common = int((rated_mask & (ov > 0)).sum())
        if common < min_common:
            continue
        norm_o = np.linalg.norm(ov)
        if norm_o == 0:
            continue
        sims.append((uid, float(np.dot(tv, ov) / (norm_t * norm_o))))
    sims.sort(key=lambda x: x[1], reverse=True)
    return [u for u, _ in sims[:top_n]]


# ── Pydantic models ────────────────────────────────────────────────────────────

class ColdStartBody(BaseModel):
    rated: Dict[int, float]   # {movie_id: user_rating}
    n: int = 8


# ══════════════════════════════════════════════════════════════════════════════
# API endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/health")
def health():
    return {"status": "ok", "ratings": len(_ratings_df), "movies": len(_movies_df)}


@app.get("/api/popular")
def get_popular(n: int = 12):
    """Global popular movies (most 4+ ratings across all users)."""
    rows = _pop_df.head(n)
    return [
        _fmt(int(r["item_id"]), {"vote_count": int(r["pop_count"]), "vote_average": round(float(r["pop_avg"]), 1)})
        for _, r in rows.iterrows()
    ]


@app.get("/api/users/{user_id}/favorites")
def get_favorites(user_id: int, n: int = 8):
    """User's highest-rated movies (≥4 stars)."""
    fav = (
        _ratings_df[(_ratings_df["user_id"] == user_id) & (_ratings_df["rating"] >= 4)]
        .sort_values("rating", ascending=False)
        .head(n)
    )
    return [_fmt(int(r["item_id"]), {"vote_average": float(r["rating"])}) for _, r in fav.iterrows()]


@app.get("/api/users/{user_id}/people-like-you")
def people_like_you(user_id: int, n: int = 10):
    """
    Finds 30 most similar users (cosine on UIM, ≥5 common movies).
    Returns movies those users liked (≥4★) that the target hasn't seen,
    ranked by sim_count then avg_rating.
    """
    similar = _cosine_similar_users(user_id, top_n=30, min_common=5)
    seen    = set(_ratings_df[_ratings_df["user_id"] == user_id]["item_id"])

    if not similar:
        return {"recs": [], "similar_count": 0}

    sim_ratings = _ratings_df[
        _ratings_df["user_id"].isin(similar) &
        (_ratings_df["rating"] >= 4) &
        ~_ratings_df["item_id"].isin(seen)
    ]
    agg = (
        sim_ratings.groupby("item_id")
        .agg(sim_count=("user_id", "nunique"), avg_rating=("rating", "mean"))
        .reset_index()
    )
    agg = agg[agg["sim_count"] >= 2].sort_values(["sim_count", "avg_rating"], ascending=False).head(n)

    recs = [
        _fmt(int(r["item_id"]), {
            "sim_count":  int(r["sim_count"]),
            "avg_rating": round(float(r["avg_rating"]), 1),
            "vote_average": round(float(r["avg_rating"]), 1),
            "vote_count":  int(r["sim_count"]),
        })
        for _, r in agg.iterrows()
    ]
    return {"recs": recs, "similar_count": len(similar)}


@app.get("/api/users/{user_id}/svd")
def svd_picks(user_id: int, n: int = 8):
    """SVD predicted top-N for the user."""
    if _svd_model is None:
        return []
    seen    = set(_ratings_df[_ratings_df["user_id"] == user_id]["item_id"])
    unseen  = [m for m in _movies_df["movie_id"].unique() if m not in seen]
    preds   = []
    for mid in unseen:
        try:
            preds.append((mid, _svd_model.predict(user_id, mid).est))
        except Exception:
            pass
    preds.sort(key=lambda x: x[1], reverse=True)
    return [_fmt(int(mid), {"vote_average": round(est, 2), "vote_count": 0}) for mid, est in preds[:n]]


@app.get("/api/cold-start/candidates")
def cold_candidates(n: int = 20):
    """Sample of well-known movies for cold-start rating."""
    sample = random.sample(_top_items_pool, min(n, len(_top_items_pool)))
    avg_map = _ratings_df.groupby("item_id")["rating"].mean().to_dict()
    cnt_map = _ratings_df.groupby("item_id")["rating"].count().to_dict()
    return [
        _fmt(mid, {
            "vote_average": round(float(avg_map.get(mid, 0)), 1),
            "vote_count":   int(cnt_map.get(mid, 0)),
        })
        for mid in sample
    ]


@app.post("/api/cold-start/recommend")
def cold_recommend(body: ColdStartBody):
    """Recommend movies based on a cold-start user's ratings dict."""
    rated = body.rated
    n     = body.n

    if not rated:
        # Fallback: global popularity
        return [
            _fmt(int(r["item_id"]), {"vote_count": int(r["pop_count"]), "vote_average": round(float(r["pop_avg"]), 1)})
            for _, r in _pop_df.head(n).iterrows()
        ]

    seen_ids = set(rated.keys())
    sims = []
    for uid in _uim.index:
        u_vec = _uim.loc[uid]
        overlap = {mid: float(u_vec.get(mid, 0)) for mid in seen_ids if u_vec.get(mid, 0) > 0}
        if len(overlap) < 2:
            continue
        new_v  = np.array([rated[m] for m in overlap])
        real_v = np.array([overlap[m] for m in overlap])
        nn     = np.linalg.norm(new_v) * np.linalg.norm(real_v)
        if nn == 0:
            continue
        sims.append((uid, float(np.dot(new_v, real_v) / nn)))

    if not sims:
        return cold_recommend(ColdStartBody(rated={}, n=n))

    sims.sort(key=lambda x: x[1], reverse=True)
    top_users = [u for u, _ in sims[:20]]

    agg = (
        _ratings_df[
            _ratings_df["user_id"].isin(top_users) &
            (_ratings_df["rating"] >= 4) &
            ~_ratings_df["item_id"].isin(seen_ids)
        ]
        .groupby("item_id").agg(cnt=("rating", "count"), avg=("rating", "mean"))
        .sort_values(["cnt", "avg"], ascending=False)
        .head(n)
        .reset_index()
    )
    return [
        _fmt(int(r["item_id"]), {"vote_average": round(float(r["avg"]), 1), "vote_count": int(r["cnt"])})
        for _, r in agg.iterrows()
    ]


# ── Serve static frontend ─────────────────────────────────────────────────────
_app_dir = Path(__file__).parent

@app.get("/")
def serve_index():
    return FileResponse(_app_dir / "index.html")
