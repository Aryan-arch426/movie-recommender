# Movie Recommender System

A collaborative filtering and content-based movie recommendation system built using the MovieLens 100k dataset.

## Project Structure

```text
movie-recommender/
│
├── data/                  # Raw and processed datasets (MovieLens 100k)
│   └── ml-100k/           # Downloaded and extracted dataset files (u.data, u.item, etc.)
├── notebooks/             # Exploratory Data Analysis & prototyping
├── src/                   # Source code modules
│   ├── __init__.py
│   └── data_loader.py     # Data loading, preprocessing, and user-item matrix generation
├── app/                   # Streamlit web application
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Dataset

This project utilizes the **MovieLens 100k** dataset provided by GroupLens Research:
- **Download URL**: [MovieLens 100k](https://files.grouplens.org/datasets/movielens/ml-100k.zip)
- **Ratings (`u.data`)**: 100,000 ratings (1-5) from 943 users on 1,682 movies.
- **Movies (`u.item`)**: Information about 1,682 movies (movie id, title, release date, genres, etc.).

## Setup Instructions

1. **Create and activate the virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. Download [MovieLens 100k](https://files.grouplens.org/datasets/movielens/ml-100k.zip) from GroupLens and extract it so `data/ml-100k/u.data` and `data/ml-100k/u.item` exist.

4. **Train the recommendation model**:
   ```powershell
   python src/train.py
   ```

5. **Start CineMatch**:
   ```powershell
   python -m streamlit run app/app.py
   ```
