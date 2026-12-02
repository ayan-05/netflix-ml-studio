"""Shared data loading / cleaning helpers used by every notebook and the app."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "netflix_titles.csv"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42

# 14 raw ratings -> 5 audience groups (documented in Task 3)
RATING_GROUP = {
    "TV-Y": "Kids", "TV-Y7": "Kids", "TV-Y7-FV": "Kids", "TV-G": "Kids", "G": "Kids",
    "TV-PG": "Family", "PG": "Family",
    "TV-14": "Teens", "PG-13": "Teens",
    "TV-MA": "Mature", "R": "Mature", "NC-17": "Mature",
    "NR": "Unrated", "UR": "Unrated",
}


def load_clean(path=DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ["director", "country", "rating", "listed_in", "duration", "type", "title"]:
        df[c] = df[c].astype(str).str.strip()
    # 'Not Given' is a placeholder for missing -> make it explicit
    for c in ["director", "country"]:
        df[c] = df[c].replace("Not Given", "Unknown")
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    df["year_added"] = df["date_added"].dt.year
    df["month_added"] = df["date_added"].dt.month
    # duration: "90 min" (movies) / "2 Seasons" (TV)
    df["duration_value"] = df["duration"].str.extract(r"(\d+)")[0].astype(float)
    df["genres"] = df["listed_in"].str.split(r",\s*")
    df["n_genres"] = df["genres"].str.len()
    df["countries"] = df["country"].str.split(r",\s*")
    df["primary_country"] = df["countries"].str[0]
    df["has_director"] = (df["director"] != "Unknown").astype(int)
    df["is_tv"] = (df["type"] == "TV Show").astype(int)
    df["rating_group"] = df["rating"].map(RATING_GROUP)
    df["decade"] = (df["release_year"] // 10 * 10).astype(int)
    return df.reset_index(drop=True)


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
