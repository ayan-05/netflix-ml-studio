# 🎬 Netflix ML Studio — Auspify Machine Learning Internship

End-to-end machine-learning project on the Netflix titles dataset (8,790 titles, 10 columns) covering **four internship tasks**:

| Task | Level | What | Headline result |
|---|---|---|---|
| 1 | Easy | Content-based recommender (weighted TF-IDF + cosine similarity) | Hybrid keeps genre overlap ≈ 0.95 while lifting audience-rating match **0.50 → 0.88** and catalogue coverage **46% → 72%** vs genres-only |
| 3 | Medium | Audience-rating classification (4 groups: Kids/Family/Teens/Mature) | Tuned Random Forest: **64% accuracy, 0.63 macro-F1** vs 46% / 0.16 majority baseline (XGBoost: 66% acc) |
| 4 | Medium | Content segmentation (K-Means, k=6) | 6 interpretable clusters (e.g. international crime series, kids' movies, horror/thrillers); silhouette 0.13 (modest, reported honestly), seed-stability ARI 0.72–0.89 |
| 5 | Advanced | Monthly titles-added forecasting | Lag-feature Random Forest wins hold-out & rolling tests (MAE ≈ 35 vs 42 naive); gain is modest, uncertainty is wide — documented |

Bonus: a **Streamlit app** (recommender + rating predictor + insight gallery).

## Project structure
```
data/netflix_titles.csv      raw dataset
src/common.py                cleaning + shared helpers
src/recommender.py           Task 1 engine (used by notebook and app)
notebooks/                   00 EDA · 01 Task1 · 03 Task3 · 04 Task4 · 05 Task5 (executed, with outputs)
app/app.py                   Streamlit demo
reports/figures/             all charts (evaluation plots and exploratory figures)
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                            # open notebooks/ in order
streamlit run app/app.py                               # demo app
```

## Key engineering decisions
* `Not Given` placeholders (29% of directors) converted to explicit `Unknown`.
* No plot text exists in the data → Task 1 uses genres/director/country/rating/era blocks; evaluation uses **offline proxy metrics** (no user data) and the README/notebook state this limitation.
* Task 3 collapses 14 sparse ratings into 4 audience groups; stratified split, class weights, macro-F1, majority baseline, ablation without type/duration.
* Task 5 drops the incomplete Sep-2021 month, compares 5 models on a 12-month hold-out **and** rolling-origin, and reports prediction intervals.

## Limitations & future work
No plot descriptions or viewing data; ratings depend on content not in metadata; only 68 monthly points with a 2020 structural break. Next: TMDB plot text + sentence embeddings, collaborative filtering, separate Movie/TV forecasts, HDBSCAN.

#Auspify #AuspifyTechnologies #AuspifyInternship #AuspifyProjects
