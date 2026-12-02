"""Streamlit demo: run with  streamlit run app/app.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd, streamlit as st
from sklearn.ensemble import RandomForestClassifier
from common import load_clean, FIG
from recommender import build_features, recommend

st.set_page_config(page_title="Netflix ML Studio", page_icon="🎬", layout="wide")
st.markdown("<h1 style='color:#e50914'>🎬 Netflix ML Studio</h1><p>Auspify ML Internship — Tasks 1, 3, 4, 5</p>", unsafe_allow_html=True)

@st.cache_data
def data(): return load_clean()

@st.cache_resource
def feats(): return build_features(data())

@st.cache_resource
def rating_model():
    d = data(); d = d[d.rating_group != "Unrated"]
    g = pd.get_dummies(d.genres.explode()).groupby(level=0).max().astype(int).add_prefix("g_")
    X = pd.concat([d[["is_tv", "release_year", "duration_value", "n_genres"]], g], axis=1)
    m = RandomForestClassifier(300, min_samples_leaf=4, class_weight="balanced_subsample", n_jobs=-1, random_state=42).fit(X, d.rating_group)
    return m, list(X.columns), sorted(g.columns)

df = data()
t1, t2, t3 = st.tabs(["🔎 Recommender (Task 1)", "🎯 Rating predictor (Task 3)", "📊 Insights (Tasks 4 & 5)"])

with t1:
    title = st.selectbox("Pick a title you liked", sorted(df.title.unique()), index=int(sorted(df.title.unique()).index("Stranger Things")) if "Stranger Things" in set(df.title) else 0)
    k = st.slider("How many recommendations", 3, 15, 8)
    if st.button("Recommend", type="primary"):
        st.dataframe(recommend(df, feats(), title, k), width="stretch", hide_index=True)

with t2:
    model, cols, gcols = rating_model()
    c1, c2 = st.columns(2)
    typ = c1.radio("Type", ["Movie", "TV Show"], horizontal=True)
    year = c1.slider("Release year", 1990, 2021, 2018)
    dur = c1.number_input("Duration (minutes, or seasons for TV)", 1, 400, 100 if typ == "Movie" else 2)
    sel = c2.multiselect("Genres", [g[2:] for g in gcols], default=["Dramas"] if typ == "Movie" else ["TV Dramas"])
    if st.button("Predict audience rating", type="primary"):
        row = {c: 0 for c in cols}; row.update(is_tv=int(typ == "TV Show"), release_year=year, duration_value=dur, n_genres=max(len(sel), 1))
        for s in sel: row["g_" + s] = 1
        p = pd.Series(model.predict_proba(pd.DataFrame([row]))[0], model.classes_).sort_values(ascending=False)
        st.success(f"Predicted audience group: **{p.index[0]}** ({p.iloc[0]:.0%})"); st.bar_chart(p)

with t3:
    for f in ["t4_clusters", "t4_cluster_rating_mix", "t5_history", "t5_holdout", "t5_forecast"]:
        if (FIG / f"{f}.png").exists(): st.image(str(FIG / f"{f}.png"), caption=f)
