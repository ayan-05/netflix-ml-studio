from build_nb import build
HDR = "import sys; sys.path.insert(0, '../src')\nfrom common import *\nimport matplotlib.pyplot as plt, seaborn as sns\nsns.set_theme(style='whitegrid', palette='deep')\nplt.rcParams['figure.figsize']=(9,4.5)\n"
cells = [
("md","# 00 · Data Understanding & Cleaning (EDA)\n**Auspify ML Internship · Netflix dataset** — foundation for Tasks 1, 3, 4 and 5.\n\n**Goals:** understand the data, find quality issues, document every cleaning decision."),
("code",HDR+"df = load_clean()\nprint(df.shape)\ndf.head()"),
("md","## 1. Data quality audit"),
("code","audit = pd.DataFrame({'dtype':df.dtypes.astype(str),'missing':df.isna().sum(),\n 'placeholder_Unknown':[(df[c]=='Unknown').sum() if df[c].dtype!='object' or c in ('director','country') else 0 for c in df.columns],\n 'n_unique':df.apply(lambda s: s.astype(str).nunique())})\naudit"),
("md","**Finding:** no true NaNs, but the raw file uses the placeholder `Not Given` for **director (~29%)** and **country (~3%)**. We convert it to `Unknown` so it is handled explicitly instead of being learned as a fake name. There is **no description/cast column**, so content similarity in Task 1 must rely on genres, director, country, rating and year."),
("code","print('duplicate show_id:', df.show_id.duplicated().sum(), '| duplicate titles:', df.title.duplicated().sum())\ndf[df.title.duplicated(keep=False)].sort_values('title')[['title','type','release_year','country']]"),
("md","## 2. Content mix"),
("code","fig, ax = plt.subplots(1,2, figsize=(12,4))\ndf['type'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax[0], colors=['#e50914','#221f1f']); ax[0].set_ylabel(''); ax[0].set_title('Movies vs TV Shows')\ndf['rating'].value_counts().plot.bar(ax=ax[1], color='#e50914'); ax[1].set_title('Raw rating distribution')\nplt.tight_layout(); savefig(fig,'eda_type_rating'); plt.show()"),
("code","fig, ax = plt.subplots(1,2, figsize=(13,4.5))\ng = df.explode('genres')['genres'].value_counts().head(15)\ng[::-1].plot.barh(ax=ax[0], color='#e50914'); ax[0].set_title('Top 15 genres')\nc = df[df.primary_country!='Unknown']['primary_country'].value_counts().head(15)\nc[::-1].plot.barh(ax=ax[1], color='#221f1f'); ax[1].set_title('Top 15 countries (primary)')\nplt.tight_layout(); savefig(fig,'eda_genre_country'); plt.show()"),
("md","## 3. Time patterns"),
("code","fig, ax = plt.subplots(1,2, figsize=(13,4.5))\ndf.groupby(['release_year','type']).size().unstack().loc[1990:].plot(ax=ax[0], color=['#e50914','#221f1f']); ax[0].set_title('Titles by release year')\ndf.groupby(['year_added','type']).size().unstack().loc[2013:].plot.bar(stacked=True, ax=ax[1], color=['#e50914','#221f1f']); ax[1].set_title('Titles added to Netflix per year')\nplt.tight_layout(); savefig(fig,'eda_time'); plt.show()\nprint('Last date in data:', df.date_added.max().date(), '-> 2021 is a PARTIAL year (important for Task 5)')"),
("code","fig, ax = plt.subplots(1,2, figsize=(12,4))\ndf[df.type=='Movie'].duration_value.plot.hist(bins=40, ax=ax[0], color='#e50914'); ax[0].set_title('Movie duration (min)')\ndf[df.type=='TV Show'].duration_value.value_counts().sort_index().head(10).plot.bar(ax=ax[1], color='#221f1f'); ax[1].set_title('TV seasons')\nplt.tight_layout(); savefig(fig,'eda_duration'); plt.show()"),
("md","## 4. Rating groups (used in Task 3)\nWe collapse 14 raw ratings into 5 audience groups: Kids, Family, Teens, Mature, Unrated."),
("code","print(df.rating_group.value_counts())\npd.crosstab(df.type, df.rating_group, normalize='index').round(3)"),
("md","**Key insight:** `type` strongly shapes ratings (TV Shows skew toward TV-MA/TV-14 labels), so a classifier gets a lot of its signal from `type`/`duration`. We will therefore always compare against a *majority-class baseline* in Task 3."),
]
build("notebooks/00_eda_cleaning.ipynb", cells)
