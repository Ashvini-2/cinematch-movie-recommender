import json
from urllib.parse import quote_plus
from urllib.request import Request, urlopen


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


def fetch_omdb_raw(title: str, api_key: str) -> dict | None:
    if not title or not api_key:
        return None

    url = (
        "https://www.omdbapi.com/"
        f"?t={quote_plus(str(title))}&plot=short&apikey={quote_plus(str(api_key))}"
    )
    req = Request(url, headers={"User-Agent": "CineMatch/1.0"})
    with urlopen(req, timeout=8) as response:
        data = json.loads(response.read().decode("utf-8"))

    if data.get("Response") == "True":
        return data
    return None


def get_movie_full_details(title: str, api_key: str) -> dict:
    """Return full movie details including ratings, release year, and genre."""
    details = _empty_details()

    try:
        data = fetch_omdb_raw(title, api_key)
    except Exception:
        return details

    if not data:
        return details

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

    return details


def get_movie_details(title: str, api_key: str) -> tuple[str, str]:
    """Backwards-compatible helper returning (plot, poster)."""
    details = get_movie_full_details(title, api_key)
    plot = details["plot"] or "Description unavailable."
    poster = details["poster"] or "N/A"
    return plot, poster