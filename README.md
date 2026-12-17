# 🎬 CineMatch — Movie Discovery & Recommendation App

CineMatch is a content-based movie discovery and recommendation platform built with **Streamlit**, **Scikit-learn**, and the **OMDb API**. Search movies by title or genre, explore random picks, inspect rich movie cards with ratings and match explanations, and save favourites to your watchlist.

> **Live Demo:** _Add your Streamlit Community Cloud URL here after deploying_

## Features

- **Search & Genre Filtering:** Search across the catalog by title/keyword, narrow results with multi-select genre filters, and jump straight from search results to similar titles via **Find Similar**.
- **Content-Based Recommendations:** Ranks the top 7 similar movies across 4,387 titles using cosine similarity computed on the fly from the TF-IDF feature matrix (`tfidf_matrix.pkl`).
- **Recommendation Explanations:** Displays match percentage badges and a **Why this match** summary based on shared genres, directors, cast, keywords, or plot themes (with automatic OMDb fallback).
- **Rich Movie Cards:** Shows posters (with custom fallback placeholders), IMDb rating, Rotten Tomatoes score, Metascore, release year, runtime, age rating, genre chips, plot synopsis, director, cast, and direct IMDb links.
- **Surprise Me & Reset:** Instantly recommends a random movie seed (respecting active genre filters) or clears all inputs and results back to the default Home state with **Reset**.
- **My Watchlist:** Add and remove movies during your session with enriched cards and a live sidebar counter badge.
- **Custom Dark Theme:** Styled with a high-contrast Jet Black (`#0A0A0A`), Cerulean Blue (`#007BA7`), and Neon Rose (`#FF2095`) palette.

## Screenshots

> _Optional: Add screenshots in a `screenshots/` folder and link them here:_
> ```markdown
> ![Home Page](screenshots/home.png)
> ![Recommendations](screenshots/recommendations.png)
> ```

## Tech Stack

- **Python**
- **Pandas & Joblib** (data handling and serialized model artifacts)
- **Scikit-learn** (TF-IDF vectorization & cosine similarity)
- **Streamlit** (UI, session state, caching, custom CSS)
- **OMDb API** (posters, ratings, release year, runtime, genre, cast, plot)

## Project Structure

```text
cinematch-movie-recommender/
├── .streamlit/
│   └── config.toml         # Custom dark theme configuration
├── src/
│   ├── main.py             # Streamlit UI, search, routing & styling
│   ├── recommend.py        # Model loading, on-the-fly similarity & explanations
│   ├── omdb_utils.py       # OMDb API metadata helper
│   ├── preprocess.py       # Data preprocessing & TF-IDF generation script
│   ├── df_cleaned.pkl      # Preprocessed movie dataset (4.5 MB)
│   └── tfidf_matrix.pkl    # TF-IDF sparse feature matrix (1.4 MB)
├── .gitignore
├── requirements.txt
└── README.md
```

## Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Ashvini-2/cinematch-movie-recommender.git](https://github.com/Ashvini-2/cinematch-movie-recommender.git)
   cd cinematch-movie-recommender
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your OMDb API key**

   Get a free API key from [omdbapi.com](https://www.omdbapi.com/apikey.aspx), then configure **one** of the following:
   - **`config.json`** in the project root (or inside `src/`):
     ```json
     {
       "OMDB_API_KEY": "your_omdb_api_key_here"
     }
     ```
   - **`.streamlit/secrets.toml`**:
     ```toml
     OMDB_API_KEY = "your_omdb_api_key_here"
     ```
   - **Environment variable**:
     ```bash
     export OMDB_API_KEY="your_omdb_api_key_here"
     ```

5. **Run the app**
   ```bash
   streamlit run src/main.py
   ```

## Deploy on Streamlit Community Cloud

1. Push your repository to GitHub (make sure `config.json`, `.streamlit/secrets.toml`, and `src/cosine_sim.pkl` are excluded).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select `Ashvini-2/cinematch-movie-recommender`, branch (`main`), and main file path: `src/main.py`.
4. Open **Advanced settings** (or **Settings → Secrets**) and add:
   ```toml
   OMDB_API_KEY = "your_omdb_api_key_here"
   ```
5. Click **Deploy**.

## Acknowledgements & My Contributions

The initial ML recommendation pipeline (data preprocessing, TF-IDF vectorization, cosine similarity matrix, and basic OMDb setup) was adapted from a YouTube tutorial: **Project 24: Build a Movie Recommendation App using Python | AI Project for Beginners** by **Siddhardhan** — [YouTube tutorial](https://youtu.be/Zc4CcUkYKJk).

**Enhancements & features I built myself:**
- Redesigned the full Streamlit UI with a custom dark theme (Jet Black, Cerulean Blue & Neon Rose)
- Built the multi-page layout (Home, My Watchlist, About) with a custom sidebar and live watchlist counter
- Added keyword search, multi-select genre filtering, a **Find Similar** flow from search results, and a **Reset** button
- Expanded `omdb_utils.py` and movie cards with IMDb/Rotten Tomatoes/Metascore ratings, release year, runtime, age rating, genre chips, director, cast, IMDb links, and poster fallbacks
- Added recommendation match scores and **"Why this match"** explanations across `recommend.py` and `main.py`
- Optimized deployment by switching from a 147 MB precomputed `cosine_sim.pkl` to on-the-fly similarity calculation using the 1.4 MB `tfidf_matrix.pkl` and `pathlib`-based paths
- Configured secure API key handling (`st.secrets` / environment variables / local `config.json`) for deployment

## Notes

- `config.json`, `.streamlit/secrets.toml`, log files (`*.log`), and the large `src/cosine_sim.pkl` are excluded from version control via `.gitignore`.
- `df_cleaned.pkl` and `tfidf_matrix.pkl` live inside `src/`, and `src/recommend.py` loads them relative to its own path via `pathlib`, so the app runs cleanly from the project root or on Streamlit Community Cloud.
- Watchlist items persist for the duration of the active Streamlit session.