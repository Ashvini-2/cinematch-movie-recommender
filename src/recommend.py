# recommend.py
import ast
import json
import logging
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("recommend.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

BASE_DIR = Path(__file__).resolve().parent

logging.info("🔁 Loading data...")
try:
    df = joblib.load(BASE_DIR / 'df_cleaned.pkl')
    tfidf_matrix = joblib.load(BASE_DIR / 'tfidf_matrix.pkl')
    if hasattr(tfidf_matrix, "tocsr"):
        tfidf_matrix = tfidf_matrix.tocsr()
    logging.info(
        "✅ Data loaded successfully. Rows: %d | Columns: %s | TF-IDF shape: %s",
        len(df),
        df.columns.tolist(),
        tfidf_matrix.shape,
    )
except Exception as e:
    logging.error("❌ Failed to load required files: %s", str(e))
    raise e


# ---------------- EXPLANATION HELPERS ----------------

_STOPWORDS = {
    "about", "after", "again", "against", "their", "there", "these", "those",
    "before", "being", "between", "could", "during", "every", "finds", "first",
    "from", "have", "into", "life", "like", "make", "more", "most", "movie",
    "must", "never", "only", "other", "over", "same", "should", "some", "story",
    "such", "than", "that", "them", "then", "they", "this", "through", "time",
    "when", "where", "which", "while", "with", "world", "would", "years", "young",
    "film", "becomes", "help", "tries", "takes", "back", "down", "just", "will",
    "also", "been", "both", "each", "even", "many", "much", "well",
    "shared", "genres", "genre", "director", "cast", "keywords",
}


def _find_col(columns, candidates):
    lower_map = {str(col).strip().lower(): col for col in columns}
    for name in candidates:
        if name in lower_map:
            return lower_map[name]
    return None


def _is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, set, dict)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _parse_csv_or_list(value) -> list[str]:
    if _is_missing(value):
        return []

    if isinstance(value, (list, tuple, set)):
        items = []
        for entry in value:
            if isinstance(entry, dict) and entry.get("name"):
                items.append(str(entry["name"]).strip())
            else:
                items.extend(_parse_csv_or_list(entry))
        return items

    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return []

    if text.startswith("[") and text.endswith("]"):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                if isinstance(parsed, (list, tuple, set)):
                    return _parse_csv_or_list(parsed)
            except Exception:
                continue

    for sep in ("|", ",", "/", ";"):
        if sep in text:
            return [part.strip() for part in text.split(sep) if part.strip()]

    return [text]


def _parse_genres(value) -> list[str]:
    if _is_missing(value):
        return []

    if isinstance(value, (list, tuple, set)):
        items = []
        for entry in value:
            if isinstance(entry, dict) and entry.get("name"):
                items.append(str(entry["name"]).strip())
            else:
                items.extend(_parse_genres(entry))
        return items

    text = str(value).strip()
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


def _extract_directors(value) -> list[str]:
    if _is_missing(value):
        return []

    parsed = None
    if isinstance(value, (list, tuple, set)):
        parsed = list(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            for loader in (json.loads, ast.literal_eval):
                try:
                    candidate = loader(text)
                    if isinstance(candidate, (list, tuple, set)):
                        parsed = list(candidate)
                        break
                except Exception:
                    continue

    if parsed is not None:
        directors = []
        for entry in parsed:
            if isinstance(entry, dict):
                job = str(entry.get("job", "")).strip().lower()
                if job == "director" and entry.get("name"):
                    directors.append(str(entry["name"]).strip())
                elif "job" not in entry and entry.get("name"):
                    directors.append(str(entry["name"]).strip())
            else:
                directors.extend(_parse_csv_or_list(entry))
        return directors

    return _parse_csv_or_list(value)


def _extract_tokens(value) -> list[str]:
    if _is_missing(value):
        return []
    if isinstance(value, (list, tuple, set)):
        text = " ".join(str(x) for x in value).lower()
    else:
        text = str(value).lower()
    return [w for w in re.findall(r"[a-z]{4,}", text) if w not in _STOPWORDS]


def _shared_items(seed_items: list[str], rec_items: list[str], limit: int) -> list[str]:
    seed_lookup = {item.lower() for item in seed_items if item}
    seen = set()
    shared = []
    for item in rec_items:
        key = item.lower()
        if key in seed_lookup and key not in seen:
            seen.add(key)
            shared.append(item)
            if len(shared) >= limit:
                break
    return shared


GENRE_COL = _find_col(df.columns, ["genres", "genre", "listed_in", "categories"])
DIRECTOR_COL = _find_col(df.columns, ["director", "directors", "crew"])
CAST_COL = _find_col(df.columns, ["cast", "actors"])
KEYWORDS_COL = _find_col(df.columns, ["keywords", "keyword"])
TEXT_COL = _find_col(
    df.columns,
    ["cleaned_text", "tags", "combined", "soup", "overview", "description", "plot"],
)

logging.info(
    "🔎 Detected explanation columns — genre=%s, director=%s, cast=%s, keywords=%s, text=%s",
    GENRE_COL,
    DIRECTOR_COL,
    CAST_COL,
    KEYWORDS_COL,
    TEXT_COL,
)


def _build_explanation(seed_row, rec_row) -> str:
    reasons = []

    if GENRE_COL:
        shared_genres = _shared_items(
            _parse_genres(seed_row[GENRE_COL]),
            _parse_genres(rec_row[GENRE_COL]),
            3,
        )
        if shared_genres:
            reasons.append(f"Shared genres: {', '.join(shared_genres)}")

    if DIRECTOR_COL:
        shared_dirs = _shared_items(
            _extract_directors(seed_row[DIRECTOR_COL]),
            _extract_directors(rec_row[DIRECTOR_COL]),
            2,
        )
        if shared_dirs:
            reasons.append(f"Same director: {', '.join(shared_dirs)}")

    if CAST_COL:
        shared_cast = _shared_items(
            _parse_csv_or_list(seed_row[CAST_COL]),
            _parse_csv_or_list(rec_row[CAST_COL]),
            2,
        )
        if shared_cast:
            reasons.append(f"Shared cast: {', '.join(shared_cast)}")

    if KEYWORDS_COL:
        shared_kw = _shared_items(
            _parse_csv_or_list(seed_row[KEYWORDS_COL]),
            _parse_csv_or_list(rec_row[KEYWORDS_COL]),
            3,
        )
        if shared_kw:
            reasons.append(f"Shared keywords: {', '.join(shared_kw)}")

    if len(reasons) < 2 and TEXT_COL:
        used_tokens = set()
        for reason in reasons:
            used_tokens.update(re.findall(r"[a-z0-9]+", reason.lower()))

        filtered_seed = [
            t for t in _extract_tokens(seed_row[TEXT_COL]) if t not in used_tokens
        ]
        filtered_rec = [
            t for t in _extract_tokens(rec_row[TEXT_COL]) if t not in used_tokens
        ]
        shared_terms = _shared_items(filtered_seed, filtered_rec, 4)
        if shared_terms:
            reasons.append(f"Similar themes: {', '.join(shared_terms)}")

    return " · ".join(reasons)


# ---------------- RECOMMENDER ----------------

def recommend_movies(movie_name, top_n=7):
    logging.info("🎬 Recommending movies for: '%s'", movie_name)

    if not movie_name or not str(movie_name).strip():
        logging.warning("⚠️ Empty movie name provided.")
        return None

    target = str(movie_name).strip().lower()
    mask = df['title'].fillna('').astype(str).str.strip().str.lower() == target
    positions = [pos for pos, matched in enumerate(mask) if matched]

    if not positions:
        logging.warning("⚠️ Movie not found in dataset.")
        return None

    idx = positions[0]
    sim_row = cosine_similarity(tfidf_matrix[idx:idx + 1], tfidf_matrix).ravel()
    sim_scores = sorted(
        enumerate(sim_row),
        key=lambda x: x[1],
        reverse=True,
    )
    top_matches = [(i, score) for i, score in sim_scores if i != idx][:top_n]

    seed_row = df.iloc[idx]
    rows = []
    for rec_idx, score in top_matches:
        clamped_score = min(max(float(score), 0.0), 1.0)
        rec_row = df.iloc[rec_idx]
        rows.append(
            {
                "title": rec_row['title'],
                "similarity": round(clamped_score, 3),
                "explanation": _build_explanation(seed_row, rec_row),
            }
        )

    result_df = pd.DataFrame(rows, columns=["title", "similarity", "explanation"])
    result_df.index = result_df.index + 1  # Start from 1 instead of 0
    result_df.index.name = "S.No."

    if rows:
        logging.info(
            "✅ Top %d recommendations ready. Best match: '%s' (score=%.3f)",
            len(rows),
            rows[0]["title"],
            rows[0]["similarity"],
        )
    else:
        logging.warning("⚠️ No similar movies found for: '%s'", movie_name)

    return result_df