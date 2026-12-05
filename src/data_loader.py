"""
Data loader module for MovieLens 100k dataset.

Loads u.data and u.item files into pandas DataFrames and builds the user-item matrix.
"""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import numpy as np


def get_default_data_dir() -> Path:
    """Returns the default path to the data directory."""
    project_root = Path(__file__).resolve().parent.parent
    base_data_dir = project_root / "data"
    
    # Check if extracted inside ml-100k subdirectory or directly in data
    if (base_data_dir / "ml-100k").exists():
        return base_data_dir / "ml-100k"
    return base_data_dir


def load_ratings(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads u.data ratings into a pandas DataFrame.
    
    Columns: user_id, item_id, rating, timestamp
    """
    data_path = Path(data_dir) if data_dir else get_default_data_dir()
    ratings_file = data_path / "u.data"
    
    if not ratings_file.exists():
        raise FileNotFoundError(f"Ratings file not found at: {ratings_file}")
    
    columns = ["user_id", "item_id", "rating", "timestamp"]
    df = pd.read_csv(
        ratings_file,
        sep="\t",
        names=columns,
        engine="python"
    )
    return df


def load_movies(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads u.item movie metadata into a pandas DataFrame.
    
    Columns include movie_id, movie_title, release_date, video_release_date,
    IMDb_URL, and 19 genre flags.
    """
    data_path = Path(data_dir) if data_dir else get_default_data_dir()
    movies_file = data_path / "u.item"
    
    if not movies_file.exists():
        raise FileNotFoundError(f"Movies file not found at: {movies_file}")
    
    genres = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western"
    ]
    columns = ["movie_id", "movie_title", "release_date", "video_release_date", "IMDb_URL"] + genres
    
    # u.item uses ISO-8859-1 (Latin-1) encoding and '|' delimiter
    df = pd.read_csv(
        movies_file,
        sep="|",
        names=columns,
        encoding="latin-1",
        engine="python"
    )
    return df


def build_user_item_matrix(ratings_df: pd.DataFrame, fill_value: float = 0.0) -> pd.DataFrame:
    """
    Builds a user-item matrix where rows represent user_id,
    columns represent item_id, and cell values represent ratings.
    """
    matrix = ratings_df.pivot(index="user_id", columns="item_id", values="rating")
    if fill_value is not None:
        matrix = matrix.fillna(fill_value)
    return matrix


def calculate_sparsity(user_item_matrix: pd.DataFrame, unrated_val: float = 0.0) -> float:
    """
    Calculates the sparsity percentage of the user-item matrix.
    Sparsity = (number of unrated cells / total cells) * 100
    """
    total_elements = user_item_matrix.shape[0] * user_item_matrix.shape[1]
    if total_elements == 0:
        return 0.0
    
    if unrated_val == 0.0:
        unrated_count = (user_item_matrix == 0.0).values.sum()
    else:
        unrated_count = user_item_matrix.isna().values.sum()
        
    sparsity = (unrated_count / total_elements) * 100.0
    return float(sparsity)


def print_dataset_summary(ratings_df: pd.DataFrame, movies_df: pd.DataFrame, user_item_matrix: pd.DataFrame) -> None:
    """Prints shapes, sparsity, and rating distribution."""
    print("=" * 60)
    print(" MOVIELENS 100K - DATASET SUMMARY")
    print("=" * 60)
    
    # 1. Shapes
    print("\n--- 1. SHAPES ---")
    print(f"Ratings DataFrame shape    : {ratings_df.shape} (rows x columns)")
    print(f"Movies DataFrame shape     : {movies_df.shape} (rows x columns)")
    print(f"User-Item Matrix shape     : {user_item_matrix.shape} (users x movies)")
    print(f"Total Unique Users         : {ratings_df['user_id'].nunique()}")
    print(f"Total Unique Movies Rated  : {ratings_df['item_id'].nunique()}")
    
    # 2. Sparsity
    sparsity = calculate_sparsity(user_item_matrix, unrated_val=0.0)
    print("\n--- 2. SPARSITY ---")
    total_cells = user_item_matrix.shape[0] * user_item_matrix.shape[1]
    rated_cells = len(ratings_df)
    print(f"Total entries (Users x Items): {total_cells:,}")
    print(f"Observed ratings             : {rated_cells:,}")
    print(f"Matrix Sparsity              : {sparsity:.2f}%")
    print(f"Matrix Density               : {100.0 - sparsity:.2f}%")
    
    # 3. Rating Distribution
    print("\n--- 3. RATING DISTRIBUTION ---")
    rating_counts = ratings_df["rating"].value_counts().sort_index()
    rating_pcts = (ratings_df["rating"].value_counts(normalize=True) * 100).sort_index()
    
    dist_df = pd.DataFrame({
        "Count": rating_counts,
        "Percentage": rating_pcts.map("{:.2f}%".format)
    })
    dist_df.index.name = "Rating"
    print(dist_df.to_string())
    
    print("\nRating Summary Statistics:")
    desc = ratings_df["rating"].describe()
    for stat, val in desc.items():
        print(f"  {stat:<8}: {val:.4f}" if isinstance(val, float) else f"  {stat:<8}: {val}")
    print("=" * 60)


if __name__ == "__main__":
    try:
        ratings = load_ratings()
        movies = load_movies()
        matrix = build_user_item_matrix(ratings, fill_value=0.0)
        print_dataset_summary(ratings, movies, matrix)
    except Exception as e:
        print(f"Error loading dataset: {e}")
