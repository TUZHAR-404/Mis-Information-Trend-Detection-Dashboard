# Let's generate two files for the user:
# 1) A ready-to-run Streamlit dashboard: app.py
# 2) A small sample dataset: sample_posts.csv

import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import textwrap
import os

# ---------- Create sample dataset ----------
np.random.seed(7)
platforms = ["X/Twitter", "Facebook", "Instagram", "YouTube", "Reddit"]
misinfo_keywords = [
    "cure", "hoax", "fake", "microchip", "5G", "chemtrails",
    "miracle", "secret", "exposed", "scam", "plandemic", "flat earth"
]
neutral_keywords = [
    "update", "news", "analysis", "report", "tutorial", "guide",
    "discussion", "review", "announcement", "highlights", "summary"
]
authors = [f"user{i}" for i in range(1, 41)]

rows = []
start = datetime.now() - timedelta(days=30)
for i in range(500):
    ts = start + timedelta(minutes=np.random.randint(0, 30*24*60))
    platform = np.random.choice(platforms, p=[0.35, 0.2, 0.15, 0.15, 0.15])
    base = " ".join(np.random.choice(neutral_keywords, size=np.random.randint(5, 10)))
    # 30% chance of mixing in a misinformation keyword
    if np.random.rand() < 0.3:
        base += " " + " ".join(np.random.choice(misinfo_keywords, size=np.random.randint(1, 3)))
    text = base + " #" + "".join(np.random.choice(list("abcdefghijklmnopqrstuvwxyz"), size=6))
    author = np.random.choice(authors)
    likes = int(np.abs(np.random.normal(50, 40)))
    shares = int(np.abs(np.random.normal(12, 10)))
    rows.append([ts.isoformat(timespec="seconds"), platform, text, author, likes, shares])

df = pd.DataFrame(rows, columns=["timestamp", "platform", "text", "author", "likes", "shares"])
sample_path = "sample_posts.csv"
df.to_csv(sample_path, index=False)

# ---------- Create Streamlit app code ----------
app_code = textwrap.dedent('''
# Social Media Misinformation Trend Dashboard
# -------------------------------------------
# How to run locally:
#   1) pip install streamlit pandas scikit-learn plotly
#   2) streamlit run app.py
#
# Optional: If you want to try quickly, use the included "sample_posts.csv".
# Data format (CSV columns):
#   timestamp (ISO-8601), platform, text, author, likes, shares
#
# Features:
# - Upload CSV or use sample
# - Quick keyword-based detector + optional lightweight ML (TF-IDF + LogisticRegression)
# - Trend lines over time, platform breakdown, top terms, engagement of flagged posts
# - Interactive filters (date range, platforms, score thresholds)
# - Export flagged posts
#
# NOTE: This is an educational demo, not a production-grade moderation system.
#       Customize the keyword list and/or train with your own labeled data to improve accuracy.

import streamlit as st
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from io import StringIO, BytesIO

import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

st.set_page_config(page_title="Misinformation Trend Dashboard", layout="wide")

# ---------- Sidebar: Data Ingestion ----------
st.sidebar.title("Data")
st.sidebar.write("Upload your CSV or use the sample:")

uploaded = st.sidebar.file_uploader("CSV with columns: timestamp, platform, text, author, likes, shares", type=["csv"])

use_sample = st.sidebar.checkbox("Use bundled sample data (sample_posts.csv)", value=not uploaded)

@st.cache_data
def load_sample():
    return pd.read_csv("sample_posts.csv")

def read_data(file):
    try:
        df = pd.read_csv(file)
    except Exception:
        file.seek(0)
        s = file.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(StringIO(s))
    return df

if uploaded is not None:
    data = read_data(uploaded)
elif use_sample:
    data = load_sample()
else:
    st.stop()

required_cols = {"timestamp", "platform", "text"}
missing = required_cols - set(map(str.lower, data.columns))
# Allow case-insensitive
colmap = {c.lower(): c for c in data.columns}
if missing:
    st.error(f"Missing required columns (case-insensitive): {missing}")
    st.stop()

# Normalize columns
df = data.rename(columns={colmap.get("timestamp","timestamp"):"timestamp",
                          colmap.get("platform","platform"):"platform",
                          colmap.get("text","text"):"text",
                          colmap.get("author","author"):"author",
                          colmap.get("likes","likes"):"likes",
                          colmap.get("shares","shares"):"shares"}).copy()

# Coerce timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp", "text", "platform"])
if "likes" in df: df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)
if "shares" in df: df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0).astype(int)
df["platform"] = df["platform"].astype(str)

min_dt, max_dt = df["timestamp"].min(), df["timestamp"].max()

# ---------- Sidebar: Filters ----------
st.sidebar.title("Filters")
date_range = st.sidebar.date_input(
    "Date range",
    value=(min_dt.date(), max_dt.date()),
    min_value=min_dt.date(),
    max_value=max_dt.date()
)
if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date = date_range
    end_date = date_range

platforms = sorted(df["platform"].unique().tolist())
selected_platforms = st.sidebar.multiselect("Platforms", platforms, default=platforms)

df = df[(df["timestamp"].dt.date >= start_date) & (df["timestamp"].dt.date <= end_date)]
df = df[df["platform"].isin(selected_platforms)]

# ---------- Sidebar: Detector Settings ----------
st.sidebar.title("Detection")

default_keywords = [
    "hoax","fake","microchip","5g","chemtrails","miracle","secret",
    "exposed","scam","plandemic","flat earth","cure","cover up","deep state"
]
kw_text = st.sidebar.text_area("Keyword list (comma separated)", value=", ".join(default_keywords))
kw_list = [k.strip().lower() for k in kw_text.split(",") if k.strip()]

kw_weight = st.sidebar.slider("Keyword score weight", 0.0, 3.0, 1.0, 0.1)
cap_weight = st.sidebar.slider("ALL-CAPS weight", 0.0, 2.0, 0.5, 0.1)
punct_weight = st.sidebar.slider("Excess punctuation weight", 0.0, 2.0, 0.4, 0.1)

threshold = st.sidebar.slider("Flag threshold (0-1)", 0.0, 1.0, 0.5, 0.05)
use_ml = st.sidebar.checkbox("Enable ML (TF-IDF + Logistic Regression)", value=False)
show_explain = st.sidebar.checkbox("Explain top features (ML mode)", value=False)

# ---------- Heuristic Scoring ----------
def count_keywords(text, kws):
    t = text.lower()
    return sum(1 for k in kws if re.search(rf"\\b{re.escape(k)}\\b", t))

def emphasis_features(text):
    allcaps = sum(1 for w in re.findall(r"\\b[A-Z]{3,}\\b", text))
    exclam = text.count("!")
    qmarks = text.count("?")
    return allcaps, exclam + qmarks

def heuristic_score(text):
    kw = count_keywords(text, kw_list)
    caps, punct = emphasis_features(text)
    # Normalize with simple logistic squashing
    raw = kw_weight*kw + cap_weight*caps + punct_weight*punct
    return 1 - np.exp(-raw)  # maps to [0,1)

df["heuristic_score"] = df["text"].astype(str).apply(heuristic_score)

# ---------- Optional: ML Model ----------
# If the user doesn't have labels, we derive weak labels from the heuristic to bootstrap a simple model.
def train_ml_model(df):
    # Weak labels: positive if heuristic_score >= threshold, else negative
    df_train = df.copy()
    df_train["label"] = (df_train["heuristic_score"] >= threshold).astype(int)
    X = df_train["text"].astype(str).fillna("")
    y = df_train["label"].values
    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y if y.sum() and (len(y)-y.sum()) else None)
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=20000)
    Xtr = vec.fit_transform(X_train)
    Xva = vec.transform(X_val)
    clf = LogisticRegression(max_iter=200, n_jobs=None)
    clf.fit(Xtr, y_train)
    val_score = clf.score(Xva, y_val)
    return vec, clf, val_score

ml_vec, ml_clf, ml_val = None, None, None
if use_ml and len(df) >= 50:
    try:
        ml_vec, ml_clf, ml_val = train_ml_model(df)
    except Exception as e:
        st.warning(f"ML training skipped due to an error: {e}")
        use_ml = False
elif use_ml:
    st.warning("Not enough data to train ML. Need at least 50 rows.")
    use_ml = False

if use_ml and ml_vec is not None and ml_clf is not None:
    X_all = ml_vec.transform(df["text"].astype(str).fillna(""))
    df["ml_proba"] = ml_clf.predict_proba(X_all)[:,1]
    df["score"] = (df["ml_proba"] + df["heuristic_score"]) / 2.0
else:
    df["score"] = df["heuristic_score"]
    df["ml_proba"] = np.nan

df["flagged"] = df["score"] >= threshold

# ---------- Header KPIs ----------
st.title("🕵️ Social Media Misinformation Trend Dashboard")
st.caption("Educational demo for exploring *potential* misinformation patterns in social posts.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Posts", f"{len(df):,}")
col2.metric("Flagged Posts", f"{df['flagged'].sum():,} ({(100*df['flagged'].mean() if len(df) else 0):.1f}%)")
col3.metric("Avg Score (All)", f"{df['score'].mean():.2f}")
if use_ml and ml_val is not None:
    col4.metric("ML Validation Accuracy", f"{ml_val:.2f}")
else:
    col4.metric("Active Detector", "Heuristic only")

# ---------- Charts: Time Series ----------
ts = df.copy()
ts["date"] = ts["timestamp"].dt.floor("D")

# Daily flagged count
daily = ts.groupby("date").agg(total=("text","count"),
                               flagged=("flagged","sum")).reset_index()
if len(daily):
    fig = px.line(daily, x="date", y=["total","flagged"], title="Daily Posts vs Flagged")
    st.plotly_chart(fig, use_container_width=True)

# Platform breakdown
plat = df.groupby("platform").agg(total=("text","count"),
                                  flagged=("flagged","sum")).reset_index()
plat["flag_rate"] = (plat["flagged"] / plat["total"]).round(3) if len(plat) else 0
if len(plat):
    fig2 = px.bar(plat.sort_values("flag_rate", ascending=False),
                  x="platform", y=["total","flagged"],
                  barmode="group", title="Platform Breakdown")
    st.plotly_chart(fig2, use_container_width=True)

# Top terms by simple frequency (non-stopword)
def top_terms(texts, k=20):
    stop = set("""a an the and or of to for in on with this that is are was were be as from by it at if not no yes
                  you we they he she i our your their about into out up down over under how what when where who why
                  rt via http https com www t co""".split())
    freq = {}
    for t in texts:
        for w in re.findall(r"[A-Za-z0-9#@']{2,}", str(t).lower()):
            if w in stop: continue
            freq[w] = freq.get(w, 0) + 1
    items = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:k]
    return pd.DataFrame(items, columns=["term","count"])

terms_all = top_terms(df["text"])
terms_flag = top_terms(df.loc[df["flagged"], "text"])
c1, c2 = st.columns(2)
with c1:
    st.subheader("Top Terms — All Posts")
    if len(terms_all):
        fig3 = px.bar(terms_all, x="term", y="count", title="Top Terms (All)")
        st.plotly_chart(fig3, use_container_width=True)
with c2:
    st.subheader("Top Terms — Flagged Only")
    if len(terms_flag):
        fig4 = px.bar(terms_flag, x="term", y="count", title="Top Terms (Flagged)")
        st.plotly_chart(fig4, use_container_width=True)

# Engagement of flagged vs non-flagged
if {"likes","shares"}.issubset(df.columns):
    agg = df.groupby("flagged").agg(avg_likes=("likes","mean"),
                                    avg_shares=("shares","mean"),
                                    posts=("text","count")).reset_index()
    fig5 = px.bar(agg, x="flagged", y=["avg_likes","avg_shares"],
                  barmode="group", title="Engagement (Avg Likes/Shares)")
    st.plotly_chart(fig5, use_container_width=True)

# ---------- Explainability (ML) ----------
if use_ml and show_explain and ml_vec is not None and ml_clf is not None:
    st.subheader("Top Features (ML)")
    try:
        coef = ml_clf.coef_[0]
        feats = np.array(ml_vec.get_feature_names_out())
        top_pos_idx = np.argsort(coef)[-20:][::-1]
        top_neg_idx = np.argsort(coef)[:20]
        top_pos = pd.DataFrame({"feature": feats[top_pos_idx], "weight": coef[top_pos_idx]})
        top_neg = pd.DataFrame({"feature": feats[top_neg_idx], "weight": coef[top_neg_idx]})
        c3, c4 = st.columns(2)
        with c3:
            st.write("Terms pushing **toward** 'misinformation'")
            st.dataframe(top_pos)
        with c4:
            st.write("Terms pushing **away from** 'misinformation'")
            st.dataframe(top_neg)
    except Exception as e:
        st.info(f"Unable to show feature weights: {e}")

# ---------- Flagged Table + Export ----------
st.subheader("Flagged Posts")
st.caption("Threshold can be tuned in the sidebar. Lower threshold catches more, higher catches less.")
view_cols = ["timestamp","platform","author","text","score","heuristic_score","ml_proba","likes","shares"]
present_cols = [c for c in view_cols if c in df.columns]
flagged = df.loc[df["flagged"], present_cols].sort_values("score", ascending=False)
st.dataframe(flagged, use_container_width=True, height=350)

def to_csv_bytesframe(frame):
    return frame.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download flagged posts (CSV)",
    data=to_csv_bytesframe(flagged),
    file_name="flagged_posts.csv",
    mime="text/csv"
)

# ---------- Footer ----------
with st.expander("About & Responsible Use"):
    st.markdown("""
This dashboard is a *research/educational* prototype. Heuristics and weak supervision can be noisy
and biased. Do **not** use this tool as a definitive arbiter of truth or to make enforcement decisions.
For production use:
- Involve domain experts and high-quality labeled data.
- Add human-in-the-loop review.
- Track false positives/negatives and iterate on features and thresholds.
- Respect platform policies, privacy, and applicable laws.
    """)
''')

app_path = "app.py"
with open(app_path, "w", encoding="utf-8") as f:
    f.write(app_code)

print("Files generated:", app_path, sample_path)
