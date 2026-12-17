from __future__ import annotations

import ast
import html
import json
import os
import random
import re
from pathlib import Path
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

import streamlit as st

from recommend import df, recommend_movies

try:
    from omdb_utils import get_movie_full_details
except ImportError:
    get_movie_full_details = None


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------- CONSTANTS & CONFIG ----------------

BASE_DIR = Path(__file__).resolve().parent

FALLBACK_GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]

MAX_SEARCH_DISPLAY = 12
MAX_OMDB_GENRE_SCAN = 20

_EXPLANATION_STOPWORDS = {
    "about", "after", "again", "against", "their", "there", "these", "those",
    "before", "being", "between", "could", "during", "every", "finds", "first",
    "from", "have", "into", "life", "like", "make", "more", "most", "movie",
    "must", "never", "only", "other", "over", "same", "should", "some", "story",
    "such", "than", "that", "them", "then", "they", "this", "through", "time",
    "when", "where", "which", "while", "with", "world", "would", "years", "young",
    "film", "becomes", "help", "tries", "takes", "back", "down", "just", "will",
}


def load_omdb_api_key() -> str:
    """Load OMDb API key from Streamlit secrets, env var, or config.json."""
    try:
        if "OMDB_API_KEY" in st.secrets:
            return str(st.secrets["OMDB_API_KEY"]).strip()
    except Exception:
        pass

    env_key = os.environ.get("OMDB_API_KEY", "").strip()
    if env_key:
        return env_key

    for candidate in (BASE_DIR / "config.json", BASE_DIR.parent / "config.json"):
        if candidate.exists():
            try:
                with open(candidate, encoding="utf-8") as file:
                    config = json.load(file)
                return str(config.get("OMDB_API_KEY", "")).strip()
            except Exception:
                continue

    return ""


OMDB_API_KEY = load_omdb_api_key()


# ---------------- DATA PARSING HELPERS ----------------


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, set, dict)):
        return False
    try:
        return bool(value != value)  # handles NaN without pandas import
    except Exception:
        return False


def _find_col(columns, candidates: list[str], contains: str = "") -> str | None:
    lower_map = {str(col).strip().lower(): col for col in columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    if contains:
        for lower_name, original_name in lower_map.items():
            if contains in lower_name:
                return original_name
    return None


def _parse_list_field(raw_value) -> list[str]:
    if _is_missing(raw_value):
        return []
    if isinstance(raw_value, (list, tuple, set)):
        items: list[str] = []
        for entry in raw_value:
            if isinstance(entry, dict) and entry.get("name"):
                items.append(str(entry["name"]).strip())
            else:
                items.extend(_parse_list_field(entry))
        return items

    text = str(raw_value).strip()
    if not text or text.upper() == "N/A":
        return []

    if text.startswith("[") and text.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                if isinstance(parsed, (list, tuple, set)):
                    return _parse_list_field(parsed)
            except Exception:
                continue

    for sep in ("|", ",", "/", ";"):
        if sep in text:
            return [part.strip() for part in text.split(sep) if part.strip()]

    return [text]


def _parse_genres(raw_value) -> list[str]:
    if _is_missing(raw_value):
        return []
    if isinstance(raw_value, (list, tuple, set)):
        items: list[str] = []
        for entry in raw_value:
            if isinstance(entry, dict) and entry.get("name"):
                items.append(str(entry["name"]).strip())
            else:
                items.extend(_parse_genres(entry))
        return items

    text = str(raw_value).strip()
    if not text or text.upper() == "N/A":
        return []

    if text.startswith("[") and text.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                if isinstance(parsed, (list, tuple, set)):
                    return _parse_genres(parsed)
            except Exception:
                continue

    for sep in ("|", ",", "/", ";"):
        if sep in text:
            return [part.strip() for part in text.split(sep) if part.strip()]

    if " " in text and "&" not in text:
        return re.findall(
            r"Science Fiction|Film Noir|TV Movie|Romantic Comedy|Talk Show|\S+",
            text,
        )

    return [text]


def _parse_director(raw_value) -> str:
    if _is_missing(raw_value):
        return ""
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if text.startswith("[") and text.endswith("]"):
            for loader in (json.loads, ast.literal_eval):
                try:
                    parsed = loader(text)
                    if isinstance(parsed, list):
                        names = [
                            str(e["name"]).strip()
                            for e in parsed
                            if isinstance(e, dict)
                            and e.get("name")
                            and str(e.get("job", "")).lower() == "director"
                        ]
                        return ", ".join(names[:2])
                except Exception:
                    continue
    return ", ".join(_parse_list_field(raw_value)[:2])


@st.cache_data(show_spinner=False)
def build_catalog_metadata(
    _dataframe,
    genre_col: str | None,
    plot_col: str | None,
    year_col: str | None,
    rating_col: str | None,
    runtime_col: str | None,
    director_col: str | None,
    cast_col: str | None,
):
    n = len(_dataframe)
    col_vals = lambda col: _dataframe[col].tolist() if col else [None] * n

    titles = _dataframe["title"].tolist()
    genres_list = col_vals(genre_col)
    plots_list = col_vals(plot_col)
    years_list = col_vals(year_col)
    ratings_list = col_vals(rating_col)
    runtimes_list = col_vals(runtime_col)
    directors_list = col_vals(director_col)
    casts_list = col_vals(cast_col)

    all_titles_set: set[str] = set()
    unique_genres: set[str] = set()
    title_genres: dict[str, set[str]] = {}
    title_meta: dict[str, dict] = {}

    for title, g_val, p_val, y_val, r_val, rt_val, d_val, c_val in zip(
        titles,
        genres_list,
        plots_list,
        years_list,
        ratings_list,
        runtimes_list,
        directors_list,
        casts_list,
    ):
        if _is_missing(title):
            continue
        t = str(title).strip()
        if not t:
            continue
        all_titles_set.add(t)

        parsed_g = _parse_genres(g_val)
        if parsed_g:
            title_genres.setdefault(t, set()).update(parsed_g)
            unique_genres.update(parsed_g)

        if t in title_meta:
            continue

        year_str = ""
        if not _is_missing(y_val):
            m = re.search(r"\b(19|20)\d{2}\b", str(y_val))
            year_str = m.group(0) if m else str(y_val).strip()

        rating_str = ""
        if not _is_missing(r_val):
            try:
                num = float(r_val)
                if num > 0:
                    rating_str = f"{num:.1f}"
            except (TypeError, ValueError):
                s = str(r_val).strip()
                if s and s.upper() != "N/A":
                    rating_str = s

        runtime_str = ""
        if not _is_missing(rt_val):
            s = str(rt_val).strip()
            if s.isdigit() and int(s) > 0:
                runtime_str = f"{s} min"
            elif re.fullmatch(r"\d+(\.\d+)?", s) and float(s) > 0:
                runtime_str = f"{int(float(s))} min"
            elif s and s.upper() != "N/A":
                runtime_str = s

        plot_str = ""
        if not _is_missing(p_val):
            s = str(p_val).strip()
            if s and s.upper() != "N/A":
                plot_str = s

        title_meta[t] = {
            "year": year_str,
            "runtime": runtime_str,
            "genre": ", ".join(parsed_g),
            "director": _parse_director(d_val),
            "actors": ", ".join(_parse_list_field(c_val)[:4]),
            "plot": plot_str,
            "imdb_rating": rating_str,
        }

    return sorted(all_titles_set), sorted(unique_genres), title_genres, title_meta


GENRE_COL = _find_col(df.columns, ["genres", "genre", "listed_in", "categories"], contains="genre")
PLOT_COL = _find_col(df.columns, ["overview", "plot", "description", "summary"])
YEAR_COL = _find_col(df.columns, ["release_date", "year", "release_year"])
RATING_COL = _find_col(df.columns, ["vote_average", "rating", "imdb_rating"])
RUNTIME_COL = _find_col(df.columns, ["runtime"])
DIRECTOR_COL = _find_col(df.columns, ["director", "directors", "crew"])
CAST_COL = _find_col(df.columns, ["cast", "actors"])

ALL_TITLES, ALL_GENRES, TITLE_GENRES, TITLE_META = build_catalog_metadata(
    df, GENRE_COL, PLOT_COL, YEAR_COL, RATING_COL, RUNTIME_COL, DIRECTOR_COL, CAST_COL
)


# ---------------- OMDB DETAILS HELPERS ----------------


def _empty_details() -> dict:
    return {
        "year": "",
        "rated": "",
        "runtime": "",
        "genre": "",
        "director": "",
        "actors": "",
        "plot": "",
        "poster": "",
        "imdb_rating": "",
        "rotten_tomatoes": "",
        "metascore": "",
        "imdb_id": "",
    }


def _has_any_detail(details: dict) -> bool:
    return any(str(v).strip() for v in details.values())


def _fetch_omdb_direct(title: str, api_key: str) -> tuple[dict, str]:
    details = _empty_details()
    if not api_key:
        return details, "OMDB_API_KEY is missing."

    url = (
        "https://www.omdbapi.com/"
        f"?t={quote_plus(str(title))}&plot=short&apikey={quote_plus(str(api_key))}"
    )
    try:
        req = Request(url, headers={"User-Agent": "CineMatch/1.0"})
        with urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return details, f"OMDb request failed: {exc}"

    if data.get("Response") != "True":
        return details, str(data.get("Error") or "Movie not found on OMDb.")

    field_map = {
        "year": "Year",
        "rated": "Rated",
        "runtime": "Runtime",
        "genre": "Genre",
        "director": "Director",
        "actors": "Actors",
        "plot": "Plot",
        "poster": "Poster",
        "imdb_rating": "imdbRating",
        "metascore": "Metascore",
        "imdb_id": "imdbID",
    }
    for key, omdb_key in field_map.items():
        val = str(data.get(omdb_key, "")).strip()
        if val and val != "N/A":
            details[key] = val

    for entry in data.get("Ratings") or []:
        source = str(entry.get("Source", "")).strip()
        value = str(entry.get("Value", "")).strip()
        if source == "Rotten Tomatoes" and value and value != "N/A":
            details["rotten_tomatoes"] = value
            break

    return details, ""


def fetch_movie_details(title: str, api_key: str) -> tuple[dict, str]:
    """Fetch movie details (caching only successful OMDb responses) + dataset fallback."""
    cache = st.session_state.setdefault("omdb_cache", {})
    cache_key = f"{title.strip().lower()}::{api_key[:6]}"
    err = ""

    if cache_key in cache:
        omdb_data = cache[cache_key]
    else:
        omdb_data = _empty_details()
        if api_key:
            if get_movie_full_details is not None:
                try:
                    candidate = get_movie_full_details(title, api_key)
                    if isinstance(candidate, dict) and _has_any_detail(candidate):
                        omdb_data.update(
                            {k: str(v).strip() for k, v in candidate.items() if k in omdb_data and v}
                        )
                except Exception:
                    pass

            if not _has_any_detail(omdb_data):
                omdb_data, err = _fetch_omdb_direct(title, api_key)

            if not err and _has_any_detail(omdb_data):
                cache[cache_key] = omdb_data

    # Merge any available metadata from df_cleaned.pkl so details still show if OMDb fails
    merged = dict(omdb_data)
    fallback = TITLE_META.get(title, {})
    for key, val in fallback.items():
        if val and not merged.get(key):
            merged[key] = val

    return merged, err


def _normalize_genre(name: str) -> str:
    norm = name.strip().lower()
    aliases = {"science fiction": "sci-fi", "scifi": "sci-fi"}
    return aliases.get(norm, norm)


def matches_genres(genre_str: str, required_genres: list[str]) -> bool:
    if not required_genres:
        return True
    if not genre_str:
        return False
    movie_genres = {
        _normalize_genre(g) for g in genre_str.split(",") if g.strip()
    }
    return all(_normalize_genre(g) in movie_genres for g in required_genres)


def _split_csv_set(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _extract_similarity(row) -> float | None:
    if row is None:
        return None
    for col in ("similarity", "score", "match_score"):
        raw = row.get(col)
        if not _is_missing(raw):
            try:
                val = float(str(raw).replace("%", "").strip())
                return val if val == val else None
            except ValueError:
                continue
    return None


def build_explanation(
    seed_title: str,
    seed_details: dict,
    rec_details: dict,
    row=None,
) -> str:
    if row is not None:
        provided = row.get("explanation")
        if not _is_missing(provided) and str(provided).strip():
            return str(provided).strip()

    reasons: list[str] = []

    seed_genres = {g.lower(): g for g in _split_csv_set(seed_details.get("genre", ""))}
    shared_genres = [
        g for g in _split_csv_set(rec_details.get("genre", "")) if g.lower() in seed_genres
    ][:3]
    if shared_genres:
        reasons.append(f"Shared genres: {', '.join(shared_genres)}")

    seed_dirs = {d.lower() for d in _split_csv_set(seed_details.get("director", ""))}
    shared_dirs = [
        d for d in _split_csv_set(rec_details.get("director", "")) if d.lower() in seed_dirs
    ]
    if shared_dirs:
        reasons.append(f"Same director: {', '.join(shared_dirs)}")

    seed_cast = {a.lower() for a in _split_csv_set(seed_details.get("actors", ""))}
    shared_cast = [
        a for a in _split_csv_set(rec_details.get("actors", "")) if a.lower() in seed_cast
    ][:2]
    if shared_cast:
        reasons.append(f"Shared cast: {', '.join(shared_cast)}")

    seed_words = {
        w
        for w in re.findall(r"[a-z]{4,}", seed_details.get("plot", "").lower())
        if w not in _EXPLANATION_STOPWORDS
    }
    rec_words = [
        w
        for w in re.findall(r"[a-z]{4,}", rec_details.get("plot", "").lower())
        if w not in _EXPLANATION_STOPWORDS and w in seed_words
    ]
    shared_words = list(dict.fromkeys(rec_words))[:3]
    if shared_words:
        reasons.append(f"Plot themes: {', '.join(shared_words)}")

    if not reasons:
        return f"Similar overall content profile to {seed_title}."

    return " · ".join(reasons)


def render_poster(poster_url: str) -> None:
    if poster_url and poster_url.startswith(("http://", "https://")):
        st.image(poster_url, use_container_width=True)
    else:
        st.markdown(
            '<div class="poster-placeholder">'
            '<span style="font-size:1.6rem;">🎬</span>'
            '<span>Poster unavailable</span>'
            '</div>',
            unsafe_allow_html=True,
        )


def build_card_details_html(
    movie_title: str,
    details: dict,
    reason_text: str = "",
    similarity: float | None = None,
) -> str:
    safe_title = html.escape(str(movie_title))

    badges: list[str] = []
    if similarity is not None:
        pct = similarity * 100 if 0 <= similarity <= 1 else similarity
        badges.append(f'<span class="match-badge">Match {pct:.0f}%</span>')
    if details.get("imdb_rating"):
        badges.append(
            f'<span class="rating-badge">★ IMDb {html.escape(details["imdb_rating"])}</span>'
        )
    if details.get("rotten_tomatoes"):
        badges.append(
            f'<span class="rt-badge">RT {html.escape(details["rotten_tomatoes"])}</span>'
        )
    if details.get("metascore"):
        badges.append(
            f'<span class="mc-badge">MC {html.escape(details["metascore"])}</span>'
        )
    badges_html = (
        f'<div class="badges-group">{"".join(badges)}</div>' if badges else ""
    )

    meta_items = [
        details.get("year", ""),
        details.get("runtime", ""),
        details.get("rated", ""),
    ]
    meta_spans = "".join(
        f'<span class="meta-item">{html.escape(item)}</span>'
        for item in meta_items
        if item
    )
    meta_html = f'<div class="movie-meta-row">{meta_spans}</div>' if meta_spans else ""

    genre_html = ""
    if details.get("genre"):
        chips = "".join(
            f'<span class="genre-chip">{html.escape(g)}</span>'
            for g in _split_csv_set(details["genre"])[:4]
        )
        genre_html = f'<div class="movie-genre-pills">{chips}</div>' if chips else ""

    reason_html = ""
    if reason_text:
        reason_html = (
            '<div class="reason-box">'
            '<span class="reason-label">Why this match</span>'
            f'<span>{html.escape(reason_text)}</span>'
            '</div>'
        )

    if details.get("plot"):
        plot_html = f'<p class="movie-plot">{html.escape(details["plot"])}</p>'
    else:
        plot_html = '<p class="movie-plot-muted">Movie description unavailable.</p>'

    credits_parts = []
    if details.get("director"):
        credits_parts.append(
            f'<div><span class="credit-label">Director:</span> '
            f'{html.escape(details["director"])}</div>'
        )
    if details.get("actors"):
        credits_parts.append(
            f'<div><span class="credit-label">Cast:</span> '
            f'{html.escape(details["actors"])}</div>'
        )
    credits_html = (
        f'<div class="movie-credits">{"".join(credits_parts)}</div>'
        if credits_parts
        else ""
    )

    imdb_link_html = ""
    imdb_id = details.get("imdb_id", "")
    if imdb_id and re.fullmatch(r"tt\d+", imdb_id):
        imdb_url = f"https://www.imdb.com/title/{imdb_id}/"
        imdb_link_html = (
            f'<a class="imdb-link" href="{imdb_url}" '
            'target="_blank" rel="noopener noreferrer">View on IMDb ↗</a>'
        )

    return (
        '<div class="movie-title-row">'
        f'<div class="movie-title">{safe_title}</div>'
        f'{badges_html}'
        '</div>'
        f'{meta_html}'
        f'{genre_html}'
        f'{reason_html}'
        f'{plot_html}'
        f'{credits_html}'
        f'{imdb_link_html}'
    )


def show_omdb_errors(errors: list[str]) -> None:
    unique_errors = list(dict.fromkeys(e for e in errors if e))
    if not unique_errors:
        return
    st.warning(
        "OMDb note: "
        + " | ".join(unique_errors[:2])
        + " — Check `OMDB_API_KEY` in `config.json` or `.streamlit/secrets.toml`."
    )


# ---------------- SESSION STATE ----------------

if "watchlist" not in st.session_state:
    st.session_state.watchlist = []

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "selected_title" not in st.session_state:
    st.session_state.selected_title = None

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "search_query" not in st.session_state:
    st.session_state.search_query = ""

if "search_genres" not in st.session_state:
    st.session_state.search_genres = []

if "search_scan_capped" not in st.session_state:
    st.session_state.search_scan_capped = False

if "view_mode" not in st.session_state:
    st.session_state.view_mode = None

if "omdb_cache" not in st.session_state:
    st.session_state.omdb_cache = {}

    def reset_home_page() -> None:
    # Reset Home page widgets
     st.session_state.home_search_input = ""
    st.session_state.home_genre_filter = []
    st.session_state.home_movie_select = None

    # Clear active results and state
    st.session_state.recommendations = None
    st.session_state.selected_title = None
    st.session_state.search_results = None
    st.session_state.search_query = ""
    st.session_state.search_genres = []
    st.session_state.search_scan_capped = False
    st.session_state.view_mode = None


# ---------------- CUSTOM CSS ----------------

st.markdown(
    """
<style>
/* ---------- Reset Button ---------- */
[class*="st-key-reset_home_btn"] button {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    color: var(--text-muted) !important;
}

[class*="st-key-reset_home_btn"] button:hover {
    background: rgba(255, 32, 149, 0.12) !important;
    border-color: rgba(255, 32, 149, 0.5) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 18px rgba(255, 32, 149, 0.22) !important;
}
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --bg-black: #0A0A0A;
    --bg-surface: #121216;
    --bg-sidebar: #0D0D10;
    --cerulean: #007BA7;
    --cerulean-bright: #33BCE8;
    --neon-rose: #FF2095;
    --neon-rose-soft: #FF6BB8;
    --text-main: #F8FAFC;
    --text-muted: #94A3B8;
    --border-subtle: rgba(255, 255, 255, 0.08);
}

.stApp,
[data-testid="stAppViewContainer"] {
    background-color: var(--bg-black);
    background-image:
        radial-gradient(circle at 12% 8%, rgba(0, 123, 167, 0.14), transparent 32%),
        radial-gradient(circle at 88% 12%, rgba(255, 32, 149, 0.12), transparent 34%);
    color: var(--text-main);
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

header[data-testid="stHeader"] {
    background: rgba(10, 10, 10, 0.72) !important;
    backdrop-filter: blur(10px);
}

.block-container {
    max-width: 1080px;
    padding-top: 2rem;
    padding-bottom: 3.5rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    color: var(--text-main);
}

hr {
    border-color: var(--border-subtle) !important;
    margin: 1.5rem 0 !important;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-subtle);
}

[data-testid="stSidebar"] hr {
    border-color: var(--border-subtle) !important;
    margin: 1.1rem 0 !important;
}

.sidebar-brand {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0 0 6px 0;
}

.sidebar-brand .brand-blue { color: var(--cerulean-bright); }
.sidebar-brand .brand-rose { color: var(--neon-rose); }

.sidebar-tagline {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin: 0 !important;
}

.sidebar-stat {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 0.82rem;
    color: var(--text-muted);
}

.sidebar-stat .stat-count {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-weight: 700;
    color: var(--neon-rose-soft);
    background: rgba(255, 32, 149, 0.14);
    border: 1px solid rgba(255, 32, 149, 0.35);
    border-radius: 999px;
    padding: 1px 10px;
    font-size: 0.8rem;
}

[data-testid="stSidebar"] [role="radiogroup"] { gap: 6px; }

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 8px 12px;
    border-radius: 10px;
    border: 1px solid transparent;
    transition: all 0.2s ease;
    width: 100%;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(0, 123, 167, 0.12);
    border-color: rgba(0, 123, 167, 0.35);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(255, 32, 149, 0.12);
    border-color: rgba(255, 32, 149, 0.45);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600;
}

/* ---------- Hero ---------- */
.hero {
    position: relative;
    width: 100%;
    box-sizing: border-box;
    padding: 48px 36px;
    margin: 4px 0 30px 0;
    border-radius: 20px;
    text-align: center;
    background:
        radial-gradient(ellipse 60% 80% at 15% 15%, rgba(0, 123, 167, 0.28), transparent 65%),
        radial-gradient(ellipse 60% 80% at 85% 85%, rgba(255, 32, 149, 0.24), transparent 65%),
        linear-gradient(145deg, #0D1116 0%, #0A0A0A 52%, #130A10 100%);
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    overflow: hidden;
}

.hero-compact { padding: 36px 32px; text-align: left; }

.hero-eyebrow {
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.26em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 0 0 16px 0 !important;
}

.hero-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: clamp(2rem, 4.4vw, 3.1rem);
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.02em;
    text-transform: uppercase;
    margin: 0 0 16px 0;
}

.hero-compact .hero-title {
    font-size: clamp(1.7rem, 3.4vw, 2.35rem);
    margin-bottom: 10px;
}

.hero-line-blue {
    display: block;
    background: linear-gradient(90deg, var(--cerulean) 0%, var(--cerulean-bright) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 18px rgba(0, 123, 167, 0.35));
}

.hero-line-rose {
    display: block;
    background: linear-gradient(90deg, var(--neon-rose) 0%, var(--neon-rose-soft) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 22px rgba(255, 32, 149, 0.32));
}

.hero-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 0.84rem;
    font-weight: 400;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    line-height: 1.7;
    color: #CBD5E1;
    max-width: 600px;
    margin: 0 auto !important;
}

.hero-compact .hero-subtitle {
    margin: 0 !important;
    text-transform: none;
    letter-spacing: 0.01em;
    font-size: 0.96rem;
}

/* ---------- Section Heading ---------- */
.section-header { margin: 8px 0 18px 0; }

.section-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text-main);
    margin: 0 0 4px 0;
}

.section-title .accent-blue { color: var(--cerulean-bright); }
.section-title .accent-rose { color: var(--neon-rose-soft); }

.section-sub {
    font-size: 0.86rem;
    color: var(--text-muted);
    margin: 0 !important;
}

/* ---------- Search Input, Selectbox & Multiselect ---------- */
[data-testid="stTextInput"] label p,
[data-testid="stSelectbox"] label p,
[data-testid="stMultiSelect"] label p {
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
}

[data-testid="stTextInput"] input {
    background-color: var(--bg-surface) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    min-height: 48px;
    color: var(--text-main) !important;
    padding: 0 14px !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stTextInput"] input:hover {
    border-color: rgba(0, 123, 167, 0.65) !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--cerulean-bright) !important;
    box-shadow: 0 0 0 3px rgba(0, 123, 167, 0.22) !important;
}

[data-baseweb="select"] > div {
    background-color: var(--bg-surface) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    min-height: 48px;
    color: var(--text-main) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-baseweb="select"] > div:hover {
    border-color: rgba(0, 123, 167, 0.65) !important;
}

[data-baseweb="select"] > div:focus-within {
    border-color: var(--cerulean-bright) !important;
    box-shadow: 0 0 0 3px rgba(0, 123, 167, 0.22) !important;
}

[data-baseweb="tag"] {
    background-color: rgba(255, 32, 149, 0.18) !important;
    border: 1px solid rgba(255, 32, 149, 0.5) !important;
    border-radius: 999px !important;
    color: #FFFFFF !important;
}

[data-baseweb="popover"] ul[role="listbox"] {
    background-color: #121216 !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
}

[data-baseweb="popover"] li[role="option"]:hover {
    background-color: rgba(0, 123, 167, 0.22) !important;
}

.search-btn-spacer { height: 27px; }

.filter-count {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin: -4px 0 12px 0 !important;
}

.filter-count strong { color: var(--cerulean-bright); }

/* ---------- Buttons ---------- */
.stButton > button {
    min-height: 48px;
    border-radius: 12px;
    padding: 0.65rem 1.25rem;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 0.92rem;
    letter-spacing: 0.02em;
    transition: transform 0.18s ease, box-shadow 0.2s ease, background 0.2s ease, border-color 0.2s ease;
}

.stButton > button p { color: inherit !important; font-weight: 600; }

.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #E0117E 0%, #FF2095 100%);
    border: 1px solid rgba(255, 32, 149, 0.7);
    color: #FFFFFF;
    box-shadow: 0 4px 22px rgba(255, 32, 149, 0.3);
}

.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 28px rgba(255, 32, 149, 0.48);
    border-color: var(--neon-rose-soft);
}

.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {
    background: rgba(0, 123, 167, 0.12);
    border: 1px solid rgba(0, 123, 167, 0.6);
    color: #E2F4FB;
}

.stButton > button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover {
    transform: translateY(-1px);
    background: rgba(0, 123, 167, 0.24);
    border-color: var(--cerulean-bright);
    box-shadow: 0 4px 22px rgba(0, 123, 167, 0.35);
    color: #FFFFFF;
}

[class*="st-key-remove_"] button {
    background: rgba(255, 32, 149, 0.08) !important;
    border: 1px solid rgba(255, 32, 149, 0.4) !important;
    color: var(--neon-rose-soft) !important;
}

[class*="st-key-remove_"] button:hover {
    background: rgba(255, 32, 149, 0.2) !important;
    border-color: var(--neon-rose) !important;
    box-shadow: 0 4px 18px rgba(255, 32, 149, 0.3) !important;
    color: #FFFFFF !important;
}

/* ---------- Movie Cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(18, 18, 22, 0.96), rgba(12, 12, 16, 0.96));
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 16px !important;
    padding: 18px !important;
    margin-bottom: 14px;
    transition: border-color 0.22s ease, box-shadow 0.22s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(0, 123, 167, 0.45) !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
}

[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.poster-placeholder {
    aspect-ratio: 2 / 3;
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
    text-align: center;
    padding: 12px;
    font-size: 0.78rem;
    color: var(--text-muted);
    background:
        radial-gradient(circle at 20% 20%, rgba(0, 123, 167, 0.16), transparent 60%),
        radial-gradient(circle at 80% 80%, rgba(255, 32, 149, 0.14), transparent 60%),
        #0F0F14;
    border: 1px dashed rgba(255, 255, 255, 0.15);
}

.movie-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 8px;
}

.movie-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.42rem;
    font-weight: 700;
    line-height: 1.2;
    color: #F8FAFC;
    margin: 0;
}

.badges-group {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
}

.match-badge,
.rating-badge,
.rt-badge,
.mc-badge {
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    white-space: nowrap;
}

.match-badge {
    color: #E2F4FB;
    background: rgba(0, 123, 167, 0.2);
    border: 1px solid rgba(51, 188, 232, 0.55);
}

.rating-badge {
    color: #FACC15;
    background: rgba(250, 204, 21, 0.12);
    border: 1px solid rgba(250, 204, 21, 0.38);
}

.rt-badge {
    color: #FFD1EA;
    background: rgba(255, 32, 149, 0.14);
    border: 1px solid rgba(255, 32, 149, 0.45);
}

.mc-badge {
    color: #CBD5E1;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.16);
}

.movie-meta-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
}

.meta-item {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted);
    padding: 3px 10px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.08);
}

.movie-genre-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 12px;
}

.genre-chip {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    padding: 3px 10px;
    border-radius: 999px;
    color: #C7EEFA;
    background: rgba(0, 123, 167, 0.16);
    border: 1px solid rgba(0, 123, 167, 0.45);
}

.reason-box {
    display: flex;
    flex-direction: column;
    gap: 3px;
    background: linear-gradient(90deg, rgba(0, 123, 167, 0.14), rgba(255, 32, 149, 0.07));
    border-left: 3px solid var(--cerulean-bright);
    border-radius: 0 10px 10px 0;
    padding: 9px 13px;
    margin: 2px 0 12px 0;
    font-size: 0.85rem;
    line-height: 1.5;
    color: #E2E8F0;
}

.reason-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--cerulean-bright);
}

.movie-plot {
    font-size: 0.94rem;
    line-height: 1.65;
    color: #CBD5E1;
    margin: 0 0 12px 0 !important;
}

.movie-plot-muted {
    font-size: 0.88rem;
    color: var(--text-muted);
    font-style: italic;
    margin: 0 0 12px 0 !important;
}

.movie-credits {
    font-size: 0.84rem;
    line-height: 1.6;
    color: var(--text-muted);
    margin: 0 0 12px 0;
}

.movie-credits .credit-label { color: #E2E8F0; font-weight: 600; }

.imdb-link {
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--cerulean-bright) !important;
    text-decoration: none;
    margin-bottom: 14px;
}

.imdb-link:hover {
    color: var(--neon-rose-soft) !important;
    text-decoration: underline;
}

.watchlist-badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--neon-rose-soft);
    background: rgba(255, 32, 149, 0.12);
    border: 1px solid rgba(255, 32, 149, 0.42);
}

/* ---------- About Page ---------- */
.about-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 24px 26px;
    margin-bottom: 18px;
}

.about-card p { color: #CBD5E1; line-height: 1.7; margin: 0 0 12px 0 !important; }
.about-card p:last-child { margin-bottom: 0 !important; }

.about-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 18px 0 22px 0;
}

.about-step {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 18px;
}

.about-step-num {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    color: var(--cerulean-bright);
    margin: 0 0 6px 0 !important;
}

.about-step-title {
    font-family: 'Space Grotesk', 'Inter', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 6px 0;
}

.about-step-desc {
    font-size: 0.86rem;
    color: var(--text-muted);
    line-height: 1.55;
    margin: 0 !important;
}

.tech-pills { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }

.tech-pill {
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.tech-pill.blue {
    color: #C7EEFA;
    background: rgba(0, 123, 167, 0.16);
    border: 1px solid rgba(0, 123, 167, 0.5);
}

.tech-pill.rose {
    color: #FFD1EA;
    background: rgba(255, 32, 149, 0.14);
    border: 1px solid rgba(255, 32, 149, 0.45);
}

[data-testid="stAlert"] {
    background-color: rgba(18, 18, 22, 0.9);
    border: 1px solid rgba(0, 123, 167, 0.35);
    border-radius: 12px;
}

@media (max-width: 720px) {
    .hero { padding: 36px 20px; }
    .hero-subtitle { font-size: 0.78rem; letter-spacing: 0.06em; }
    .search-btn-spacer { height: 0; }
    .about-grid { grid-template-columns: 1fr; }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<span class="brand-blue">Cine</span>'
        '<span class="brand-rose">Match</span>'
        '</div>'
        '<p class="sidebar-tagline">Your personal movie discovery platform.</p>',
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Home", "❤️ My Watchlist", "ℹ️ About"],
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-stat">'
        '<span>Saved Watchlist</span>'
        f'<span class="stat-count">{len(st.session_state.watchlist)}</span>'
        '</div>',
        unsafe_allow_html=True,
    )
def reset_home_page() -> None:
    # Reset Home page widgets
    st.session_state.home_search_input = ""
    st.session_state.home_genre_filter = []
    st.session_state.home_movie_select = None

    # Clear active results and state
    st.session_state.recommendations = None
    st.session_state.selected_title = None
    st.session_state.search_results = None
    st.session_state.search_query = ""
    st.session_state.search_genres = []
    st.session_state.search_scan_capped = False
    st.session_state.view_mode = None

# ---------------- HOME PAGE ----------------

if page == "🏠 Home":
    st.markdown(
        '<div class="hero">'
        '<p class="hero-eyebrow">Your Personal Movie Discovery Platform</p>'
        '<div class="hero-title">'
        '<span class="hero-line-blue">Discover Your Next</span>'
        '<span class="hero-line-rose">Favourite Movie</span>'
        '</div>'
        '<p class="hero-subtitle">'
        'Explore movies · uncover hidden gems · find stories that match your taste'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not OMDB_API_KEY:
        st.warning(
            "OMDB_API_KEY was not found in `config.json`, `.streamlit/secrets.toml`, "
            "or environment variables. Only local dataset details can be shown."
        )

    # Always-visible Search + Genre Filter + Search Button
    genre_options = ALL_GENRES if ALL_GENRES else FALLBACK_GENRES

    search_col, genre_col, btn_col = st.columns([2.2, 1.5, 0.9])

    with search_col:
        search_query = st.text_input(
            "Search movies",
            placeholder="Type a title or keyword (e.g., Batman, Matrix)...",
            key="home_search_input",
        )

    with genre_col:
        selected_genres = st.multiselect(
            "Filter by genre",
            genre_options,
            placeholder="All genres",
            key="home_genre_filter",
        )

    with btn_col:
        st.markdown('<div class="search-btn-spacer"></div>', unsafe_allow_html=True)
        search_clicked = st.button(
            "🔍 Search",
            type="primary",
            use_container_width=True,
        )

    # Filter catalog immediately when dataset has genres
    if selected_genres and ALL_GENRES:
        selected_set = set(selected_genres)
        filtered_movies = [
            t for t in ALL_TITLES if selected_set.issubset(TITLE_GENRES.get(t, set()))
        ]
        st.markdown(
            f'<p class="filter-count">Showing <strong>{len(filtered_movies)}</strong> '
            f'of {len(ALL_TITLES)} movies matching '
            f'<strong>{html.escape(", ".join(selected_genres))}</strong></p>',
            unsafe_allow_html=True,
        )
    else:
        filtered_movies = ALL_TITLES

    if not ALL_GENRES:
        st.caption(
            f"Loaded dataset columns: `{', '.join(map(str, df.columns.tolist()))}` — "
            "no genre column detected, so genre filtering checks OMDb when searching with a keyword."
        )

    selected_movie = st.selectbox(
        "Or pick a movie for recommendations",
        filtered_movies,
        index=None,
        placeholder=(
            "Select a movie..."
            if filtered_movies
            else "No movies match selected genres"
        ),
        key="home_movie_select",
    )

    col1, col2, col3 = st.columns([1.4, 1.2, 0.7])

    with col1:
        recommend_clicked = st.button(
            "🚀 Recommend Similar Movies",
            type="secondary",
            use_container_width=True,
        )

    with col2:
        surprise_clicked = st.button(
            "🎲 Surprise Me",
            type="secondary",
            use_container_width=True,
        )

    with col3:
        st.button(
            "↺ Reset",
            key="reset_home_btn",
            type="secondary",
            use_container_width=True,
            on_click=reset_home_page,
        )

    # Handle Search button
    if search_clicked:
        query = search_query.strip()
        if not query and not selected_genres:
            st.warning("Enter a movie title or select at least one genre to search.")
        elif selected_genres and not ALL_GENRES and not query:
            st.info(
                "Enter a movie keyword to filter by genre via OMDb "
                "(because `df_cleaned.pkl` has no `genres` column)."
            )
        else:
            with st.spinner("Searching movies..."):
                candidates = (
                    [t for t in filtered_movies if query.lower() in t.lower()]
                    if query
                    else list(filtered_movies)
                )

                scan_capped = False
                scan_errors: list[str] = []
                if selected_genres and not ALL_GENRES:
                    scan_capped = len(candidates) > MAX_OMDB_GENRE_SCAN
                    matched = []
                    for title in candidates[:MAX_OMDB_GENRE_SCAN]:
                        det, err = fetch_movie_details(title, OMDB_API_KEY)
                        if err:
                            scan_errors.append(err)
                        if matches_genres(det["genre"], selected_genres):
                            matched.append(title)
                    candidates = matched
                    show_omdb_errors(scan_errors)

                st.session_state.search_results = candidates
                st.session_state.search_query = query
                st.session_state.search_genres = list(selected_genres)
                st.session_state.search_scan_capped = scan_capped
                st.session_state.view_mode = "search"

    # Handle Recommend / Surprise buttons
    if recommend_clicked or surprise_clicked:
        if surprise_clicked:
            if not filtered_movies:
                st.warning("No movies match those genres. Try removing a filter.")
                movie_to_recommend = None
            else:
                movie_to_recommend = random.choice(filtered_movies)
        else:
            movie_to_recommend = selected_movie
            if not movie_to_recommend:
                st.warning("Please select a movie first.")

        if movie_to_recommend:
            st.session_state.selected_title = movie_to_recommend
            with st.spinner("Finding movies you'll love..."):
                st.session_state.recommendations = recommend_movies(movie_to_recommend)
                st.session_state.view_mode = "recommend"

    # ---------------- DISPLAY SEARCH RESULTS ----------------
    if (
        st.session_state.view_mode == "search"
        and st.session_state.search_results is not None
    ):
        st.divider()
        results_list = st.session_state.search_results
        label_parts = []
        if st.session_state.search_query:
            label_parts.append(f'"{html.escape(st.session_state.search_query)}"')
        if st.session_state.search_genres:
            label_parts.append(html.escape(", ".join(st.session_state.search_genres)))
        heading_label = " · ".join(label_parts) if label_parts else "All Movies"

        shown = results_list[:MAX_SEARCH_DISPLAY]
        sub_text = f"Showing {len(shown)} of {len(results_list)} matching movie(s)."
        if len(results_list) > MAX_SEARCH_DISPLAY:
            sub_text += " Add a keyword or genre to narrow down results."

        st.markdown(
            '<div class="section-header">'
            '<div class="section-title">'
            'Search Results: '
            f'<span class="accent-blue">{heading_label}</span>'
            '</div>'
            f'<p class="section-sub">{sub_text}</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.search_scan_capped:
            st.caption(
                f"Checked the first {MAX_OMDB_GENRE_SCAN} title matches against OMDb genres."
            )

        if not results_list:
            st.info("No matching movies found. Try a broader title or fewer genres.")
        else:
            fetched_cards = []
            omdb_errors: list[str] = []
            for movie_title in shown:
                details, err = fetch_movie_details(movie_title, OMDB_API_KEY)
                if err:
                    omdb_errors.append(err)
                fetched_cards.append((movie_title, details))

            show_omdb_errors(omdb_errors)

            for i, (movie_title, details) in enumerate(fetched_cards):
                with st.container(border=True):
                    col1, col2 = st.columns([1, 3.6])
                    with col1:
                        render_poster(details["poster"])
                    with col2:
                        st.markdown(
                            build_card_details_html(movie_title, details),
                            unsafe_allow_html=True,
                        )
                        btn_a, btn_b = st.columns([1, 1])
                        with btn_a:
                            if st.button(
                                "🚀 Find Similar",
                                key=f"sim_{i}_{movie_title}",
                                type="secondary",
                                use_container_width=True,
                            ):
                                st.session_state.selected_title = movie_title
                                with st.spinner("Finding movies you'll love..."):
                                    st.session_state.recommendations = recommend_movies(
                                        movie_title
                                    )
                                    st.session_state.view_mode = "recommend"
                                st.rerun()
                        with btn_b:
                            if movie_title in st.session_state.watchlist:
                                st.markdown(
                                    '<span class="watchlist-badge">♥ In Your Watchlist</span>',
                                    unsafe_allow_html=True,
                                )
                            else:
                                if st.button(
                                    "♡ Add to Watchlist",
                                    key=f"search_watch_{i}_{movie_title}",
                                    type="secondary",
                                    use_container_width=True,
                                ):
                                    st.session_state.watchlist.append(movie_title)
                                    st.rerun()

    # ---------------- DISPLAY RECOMMENDATIONS ----------------
    elif (
        st.session_state.view_mode == "recommend"
        and st.session_state.recommendations is not None
    ):
        st.divider()

        if st.session_state.search_results is not None:
            if st.button("← Back to Search Results", type="secondary"):
                st.session_state.view_mode = "search"
                st.rerun()

        seed_title = str(st.session_state.selected_title)
        safe_selected = html.escape(seed_title)
        st.markdown(
            '<div class="section-header">'
            '<div class="section-title">'
            'Movies Similar to '
            f'<span class="accent-rose">{safe_selected}</span>'
            '</div>'
            '<p class="section-sub">'
            'Recommendations generated using content-based filtering.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        recommendations = st.session_state.recommendations
        if getattr(recommendations, "empty", False):
            st.info("No similar movies found. Try selecting another title.")
        else:
            seed_details, seed_err = fetch_movie_details(seed_title, OMDB_API_KEY)
            omdb_errors: list[str] = [seed_err] if seed_err else []
            fetched_cards = []

            for _, row in recommendations.iterrows():
                movie_title = str(row["title"])
                details, err = fetch_movie_details(movie_title, OMDB_API_KEY)
                if err:
                    omdb_errors.append(err)
                reason_text = build_explanation(seed_title, seed_details, details, row)
                similarity = _extract_similarity(row)
                fetched_cards.append((movie_title, details, reason_text, similarity))

            show_omdb_errors(omdb_errors)

            for i, (movie_title, details, reason_text, similarity) in enumerate(fetched_cards):
                with st.container(border=True):
                    col1, col2 = st.columns([1, 3.6])
                    with col1:
                        render_poster(details["poster"])
                    with col2:
                        st.markdown(
                            build_card_details_html(
                                movie_title,
                                details,
                                reason_text=reason_text,
                                similarity=similarity,
                            ),
                            unsafe_allow_html=True,
                        )
                        if movie_title in st.session_state.watchlist:
                            st.markdown(
                                '<span class="watchlist-badge">♥ In Your Watchlist</span>',
                                unsafe_allow_html=True,
                            )
                        else:
                            if st.button(
                                "♡ Add to Watchlist",
                                key=f"watch_{i}_{movie_title}",
                                type="secondary",
                            ):
                                st.session_state.watchlist.append(movie_title)
                                st.rerun()


# ---------------- WATCHLIST PAGE ----------------

elif page == "❤️ My Watchlist":
    st.markdown(
        '<div class="hero hero-compact">'
        '<p class="hero-eyebrow">Saved Picks</p>'
        '<div class="hero-title">'
        '<span class="hero-line-rose">My Watchlist</span>'
        '</div>'
        '<p class="hero-subtitle">'
        'Keep track of every movie you want to watch next.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.watchlist:
        st.info("Your watchlist is empty. Discover some movies on the Home page first!")
    else:
        fetched_cards = []
        omdb_errors: list[str] = []
        for movie in st.session_state.watchlist:
            details, err = fetch_movie_details(str(movie), OMDB_API_KEY)
            if err:
                omdb_errors.append(err)
            fetched_cards.append((str(movie), details))

        show_omdb_errors(omdb_errors)

        for i, (movie, details) in enumerate(fetched_cards):
            with st.container(border=True):
                col1, col2, col3 = st.columns([0.85, 3.4, 1.0])
                with col1:
                    render_poster(details["poster"])
                with col2:
                    st.markdown(
                        build_card_details_html(movie, details),
                        unsafe_allow_html=True,
                    )
                with col3:
                    if st.button(
                        "Remove",
                        key=f"remove_{i}_{movie}",
                        type="secondary",
                        use_container_width=True,
                    ):
                        st.session_state.watchlist.remove(movie)
                        st.rerun()


# ---------------- ABOUT PAGE ----------------

elif page == "ℹ️ About":
    st.markdown(
        '<div class="hero hero-compact">'
        '<p class="hero-eyebrow">How It Works</p>'
        '<div class="hero-title">'
        '<span class="hero-line-blue">About CineMatch</span>'
        '</div>'
        '<p class="hero-subtitle">'
        'Content-based movie discovery tailored to what you already love.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="about-card">'
        '<p>CineMatch is a movie discovery and recommendation platform designed to '
        'help you uncover films similar to your favourites without endless scrolling.</p>'
        '<p>Under the hood, it applies content-based filtering with TF-IDF vectorization '
        'and cosine similarity to match movie attributes and surface relevant picks.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="about-grid">'
        '<div class="about-step">'
        '<p class="about-step-num">01 / FILTER & PICK</p>'
        '<div class="about-step-title">Search or Filter by Genre</div>'
        '<p class="about-step-desc">Search any title, narrow down by genre, or hit Surprise Me for a random pick.</p>'
        '</div>'
        '<div class="about-step">'
        '<p class="about-step-num">02 / MATCH</p>'
        '<div class="about-step-title">TF-IDF & Cosine Similarity</div>'
        '<p class="about-step-desc">Scores textual similarity across movie attributes to rank the closest matches.</p>'
        '</div>'
        '<div class="about-step">'
        '<p class="about-step-num">03 / ENRICH</p>'
        '<div class="about-step-title">Rich OMDb Cards</div>'
        '<p class="about-step-desc">Displays ratings, year, runtime, genres, cast, plots, and match explanations.</p>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="about-card">'
        '<div class="section-title" style="font-size:1.15rem;margin-bottom:4px;">'
        'Technologies <span class="accent-blue">Used</span>'
        '</div>'
        '<div class="tech-pills">'
        '<span class="tech-pill blue">Python</span>'
        '<span class="tech-pill rose">Pandas</span>'
        '<span class="tech-pill blue">Scikit-learn</span>'
        '<span class="tech-pill rose">Streamlit</span>'
        '<span class="tech-pill blue">OMDb API</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )