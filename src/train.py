"""
Training script for MovieLens 100k SVD Recommender.

Trains a Surprise SVD model on the full ratings dataset and saves the
serialized model to models/svd_model.pkl using pickle.
"""

import os
import sys
import time
import pickle
from pathlib import Path

# Ensure local directories for Surprise / Matplotlib to avoid sandbox permission issues
project_root = Path(__file__).resolve().parent.parent
os.environ.setdefault("SURPRISE_DATA_FOLDER", str(project_root / ".surprise_data"))
os.environ.setdefault("MPLCONFIGDIR", str(project_root / ".matplotlib"))

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from surprise import Dataset, Reader, SVD
from src.data_loader import load_ratings


def train_and_save_svd(
    ratings_path: Path = None,
    output_path: Path = None,
    random_state: int = 42,
    n_factors: int = 100,
    n_epochs: int = 20,
    lr_all: float = 0.005,
    reg_all: float = 0.02,
) -> Path:
    """
    Trains an SVD model on the full ratings dataset and serializes it to disk.

    Parameters:
        ratings_path: Optional custom path to data directory.
        output_path: Optional custom destination file path for pickled model.
        random_state: Random seed for reproducibility.
        n_factors: Number of latent factors.
        n_epochs: Number of SGD iterations.
        lr_all: Learning rate for all parameters.
        reg_all: Regularization term for all parameters.

    Returns:
        Path to the saved model file.
    """
    if output_path is None:
        models_dir = project_root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        output_path = models_dir / "svd_model.pkl"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🎬 SVD MODEL TRAINING (FULL DATASET)")
    print("=" * 60)

    # 1. Load full ratings
    print("\n[1/4] Loading ratings dataset...")
    ratings_df = load_ratings(ratings_path)
    print(f"      Total ratings loaded: {len(ratings_df):,}")
    print(f"      Unique users        : {ratings_df['user_id'].nunique():,}")
    print(f"      Unique movies       : {ratings_df['item_id'].nunique():,}")

    # 2. Build Surprise full trainset
    print("\n[2/4] Constructing full Surprise trainset...")
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(
        ratings_df[["user_id", "item_id", "rating"]], reader
    )
    full_trainset = data.build_full_trainset()
    print(f"      Trainset built: {full_trainset.n_users} users, {full_trainset.n_items} items.")

    # 3. Initialize and fit SVD model
    print(f"\n[3/4] Fitting SVD model (n_factors={n_factors}, n_epochs={n_epochs}, lr={lr_all}, reg={reg_all})...")
    start_time = time.time()
    algo = SVD(
        n_factors=n_factors,
        n_epochs=n_epochs,
        lr_all=lr_all,
        reg_all=reg_all,
        random_state=random_state,
    )
    algo.fit(full_trainset)
    elapsed = time.time() - start_time
    print(f"      Model training complete in {elapsed:.2f} seconds.")

    # 4. Save model with pickle
    print(f"\n[4/4] Saving trained model to {output_path}...")
    with open(output_path, "wb") as f:
        pickle.dump(algo, f)
    print(f"      Model successfully saved ({output_path.stat().st_size:,} bytes).")

    # 5. Quick sanity check
    print("\n[Verification] Loading pickled model and verifying a test prediction...")
    with open(output_path, "rb") as f:
        loaded_algo = pickle.load(f)
    test_pred = loaded_algo.predict(1, 1)
    print(f"      Sample prediction (user=1, movie=1): est = {test_pred.est:.2f}")

    print("=" * 60)
    print(" Training and serialization completed successfully!")
    print("=" * 60)
    return output_path


def main():
    train_and_save_svd()


if __name__ == "__main__":
    main()
