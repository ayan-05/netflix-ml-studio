"""Content-based recommender (Task 1) - used by the notebook AND the Streamlit app."""
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DEFAULT_W = dict(genres=0.60, director=0.12, country=0.10, rating=0.08, type=0.05, era=0.05)


def _tokens(lists, prefix=""):
    return [" ".join(prefix + t.lower().replace(" ", "_").replace("&", "and").replace("'", "") for t in l) for l in lists]


def build_features(df, weights=None):
    w = {**DEFAULT_W, **(weights or {})}
    blocks = {}
    blocks["genres"] = TfidfVectorizer(token_pattern=r"\S+").fit_transform(_tokens(df.genres))
    dirs = df.director.where(df.director != "Unknown", "").str.split(r",\s*").apply(lambda l: [x for x in l if x])
    blocks["director"] = TfidfVectorizer(token_pattern=r"\S+").fit_transform(_tokens(dirs))
    cn = df.countries.apply(lambda l: [c for c in l if c != "Unknown"])
    blocks["country"] = TfidfVectorizer(token_pattern=r"\S+").fit_transform(_tokens(cn))
    blocks["rating"] = TfidfVectorizer(token_pattern=r"\S+").fit_transform(df.rating_group.fillna("na"))
    blocks["type"] = TfidfVectorizer(token_pattern=r"\S+").fit_transform(df.type.str.replace(" ", "_"))
    blocks["era"] = TfidfVectorizer(token_pattern=r"\S+").fit_transform("d" + df.decade.astype(str))
    parts = [normalize(blocks[k]) * np.sqrt(w[k]) for k in blocks if w[k] > 0]
    return normalize(hstack(parts).tocsr())


def recommend(df, X, title, k=10):
    idx = df.index[df.title.str.lower() == title.lower()]
    if len(idx) == 0:
        raise KeyError(f"'{title}' not found")
    i = idx[0]
    sims = (X @ X[i].T).toarray().ravel()
    sims[df.title.str.lower().values == title.lower()] = -1  # drop the title itself / duplicates
    top = np.argsort(-sims)[:k]
    out = df.iloc[top][["title", "type", "release_year", "rating", "listed_in", "country"]].copy()
    out.insert(1, "similarity", sims[top].round(3))
    return out.reset_index(drop=True)
