# EmotionsByHarsh.py â€” Emotion Studio v2
# Clean, modular Streamlit dashboard for 6-class emotion classification.
# Author: Harsh Raundal (https://github.com/BlacklegCODE)

import html
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

# ---------------- Configuration & Palette ----------------
st.set_page_config(
    page_title="Emotion Studio",
    page_icon="ðŸ§ ",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSV_PATH = "emotions.csv.gz"
AUTHOR_TEXT = "Code Author â€” Harsh Raundal"
AUTHOR_LINK = "https://github.com/BlacklegCODE"

EMOTION_MAP = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
EMOJI_MAP = {
    0: "ðŸ˜¢",
    1: "ðŸ˜„",
    2: "ðŸ˜",
    3: "ðŸ˜¡",
    4: "ðŸ˜¨",
    5: "ðŸ˜²",
}
COLOR_MAP = {
    0: "#60A5FA",  # Sadness â€” cool sky blue
    1: "#34D399",  # Joy â€” emerald
    2: "#F472B6",  # Love â€” soft rose
    3: "#F87171",  # Anger â€” coral red
    4: "#A78BFA",  # Fear â€” soft violet
    5: "#FBBF24",  # Surprise â€” warm amber
}
BG_TINT_MAP = {
    0: "rgba(96, 165, 250, 0.12)",
    1: "rgba(52, 211, 153, 0.12)",
    2: "rgba(244, 114, 182, 0.12)",
    3: "rgba(248, 113, 113, 0.12)",
    4: "rgba(167, 139, 250, 0.12)",
    5: "rgba(251, 191, 36, 0.12)",
}
CLASS_LIST = np.array([0, 1, 2, 3, 4, 5])
EMOTION_NAMES = [EMOTION_MAP[k].capitalize() for k in CLASS_LIST]
EMOTION_COLORS = [COLOR_MAP[k] for k in CLASS_LIST]
NAME_TO_COLOR = {EMOTION_MAP[k].capitalize(): COLOR_MAP[k] for k in CLASS_LIST}

SAMPLE_PROMPTS = {
    0: "i feel so exhausted and lonely today like nothing is going right",
    1: "i am genuinely thrilled and proud of how well our project turned out",
    2: "i feel so grateful and affectionate toward the people who stand by me",
    3: "i am furious about how unfairly they handled the entire situation",
    4: "my heart is racing because i feel nervous and afraid of what happens next",
    5: "i was completely stunned and amazed when they announced the winner",
}

NAV_ITEMS = [
    "Overview",
    "Live Analyzer",
    "Batch Analyzer",
    "Model Lab",
    "Emotion Examples",
    "Dataset Analytics",
    "Help & Guide",
]

MAX_TIMELINE = 40
MAX_TRAIN_SAMPLES = 25000
MAX_BATCH_ROWS = 5000

FALLBACK_SAMPLES = [
    ("i just feel really helpless and heavy hearted", 4),
    ("i gave up my internship and am feeling distraught", 4),
    ("i feel nervous walking home alone in the dark", 4),
    ("i dont know i feel so lost and empty", 0),
    ("i feel so stupid and disappointed about failing", 0),
    ("today feels sad and lonely without my friends", 0),
    ("i feel like i am actually getting something useful out of it", 1),
    ("i am thrilled excited and proud of this achievement", 1),
    ("what a wonderful joyful morning full of energy", 1),
    ("i feel so much love and tender care for my family", 2),
    ("she looked at him with sweet romantic affection", 2),
    ("i adore how loyal loving and supportive you are", 2),
    ("i feel anger when i see someone treated unfairly", 3),
    ("stop being so rude and infuriating right now", 3),
    ("that careless mistake makes me furious and bitter", 3),
    ("what a surprising turn of events!", 5),
    ("wow that sudden announcement shocked and amazed me", 5),
    ("i was completely stunned to see them there", 5),
]

# ---------------- Refined Minimal CSS ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1260px;
    }

    .hero-banner {
        background: linear-gradient(125deg, #131C31 0%, #172038 55%, #1E2448 100%);
        border: 1px solid #26334D;
        border-left: 4px solid #6366F1;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0;
    }

    .result-card {
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        display: flex;
        align-items: center;
        gap: 1.15rem;
        border: 1px solid #243044;
        margin-bottom: 0.75rem;
    }
    .result-emoji {
        font-size: 3.6rem;
        line-height: 1;
        flex-shrink: 0;
    }
    .result-meta {
        display: flex;
        flex-direction: column;
        gap: 0.2rem;
    }
    .result-kicker {
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94A3B8;
    }
    .result-label {
        font-size: 1.85rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .result-detail {
        font-size: 0.9rem;
        color: #CBD5E1;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.5rem 0 0.25rem 0;
    }
    .emo-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.36rem 0.78rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        border: 1px solid #243044;
        background: #131C31;
        color: #F1F5F9;
    }
    .emo-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
    }

    .example-item {
        background: #11192C;
        border: 1px solid #1E293B;
        border-radius: 9px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.45rem;
        font-size: 0.91rem;
        color: #E2E8F0;
        line-height: 1.45;
    }
    .example-meta {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }

    .sb-brand {
        font-size: 1.18rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
        margin-bottom: 0.1rem;
    }
    .sb-sub {
        font-size: 0.8rem;
        color: #94A3B8;
        margin-bottom: 0.75rem;
    }
    .sb-footer {
        font-size: 0.78rem;
        color: #94A3B8;
        line-height: 1.5;
        padding-top: 0.4rem;
    }
    .sb-footer a {
        color: #818CF8;
        text-decoration: none;
        font-weight: 500;
    }
    .sb-footer a:hover {
        text-decoration: underline;
    }

    .app-footer {
        margin-top: 2.2rem;
        padding-top: 0.9rem;
        border-top: 1px solid #1E293B;
        font-size: 0.8rem;
        color: #64748B;
        text-align: center;
    }
    .app-footer a {
        color: #818CF8;
        text-decoration: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- Plotting Theme Helper ----------------
def style_fig(fig, title=None, height=340, margin=None, show_legend=False):
    """Apply a consistent dark-slate layout to every Plotly figure."""
    m = margin if margin is not None else dict(l=18, r=18, t=46 if title else 24, b=28)
    layout_kwargs = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#CBD5E1", size=12),
        height=height,
        margin=m,
        showlegend=show_legend,
        hoverlabel=dict(
            bgcolor="#131C31",
            bordercolor="#334155",
            font=dict(color="#F8FAFC", family="Inter, system-ui, sans-serif"),
        ),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", linecolor="#243044"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155", linecolor="#243044"),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color="#F1F5F9", family="Inter, system-ui, sans-serif"),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    return fig


def esc(text):
    """Escape text safely for HTML display."""
    return html.escape(str(text))


# ---------------- Session State & Navigation Callbacks ----------------
if "nav_radio" not in st.session_state:
    st.session_state.nav_radio = "Overview"
if "pred_history" not in st.session_state:
    st.session_state.pred_history = []
if "timeline" not in st.session_state:
    st.session_state.timeline = []
if "chosen_emo" not in st.session_state:
    st.session_state.chosen_emo = 1  # Joy selected by default
if "examples_seed" not in st.session_state:
    st.session_state.examples_seed = 42
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def set_nav(page):
    st.session_state.nav_radio = page


def set_sample_text(text):
    st.session_state.input_text = text


def clear_history():
    st.session_state.pred_history = []
    st.session_state.timeline = []
    st.session_state.last_result = None


def shuffle_examples():
    st.session_state.examples_seed += 1


# ---------------- Data Loading ----------------
@st.cache_data(show_spinner=False)
def load_dataset(path):
    """Load emotions CSV/CSV.GZ and return (raw_df, dedup_df, eda_stats, is_fallback)."""
    raw_df = None
    is_fallback = False

    if os.path.exists(path):
        try:
            tmp = pd.read_csv(path, compression="infer", encoding="utf-8")
            if tmp.shape[1] >= 2:
                tmp = tmp.iloc[:, :2].copy()
                tmp.columns = ["text", "label"]
                raw_df = tmp
        except Exception:
            raw_df = None

    if raw_df is None or len(raw_df) < 6:
        raw_df = pd.DataFrame(FALLBACK_SAMPLES, columns=["text", "label"])
        is_fallback = True

    null_rows = int(raw_df["text"].isna().sum() + raw_df["label"].isna().sum())
    cleaned = raw_df.dropna(subset=["text", "label"]).copy()
    cleaned["text"] = cleaned["text"].astype(str).str.strip()
    empty_rows = int((cleaned["text"] == "").sum())
    cleaned = cleaned[cleaned["text"] != ""].copy()
    cleaned["label"] = cleaned["label"].astype(int)
    cleaned = cleaned[cleaned["label"].isin(CLASS_LIST)].copy()

    dup_texts = int(cleaned["text"].duplicated().sum())
    dedup_df = cleaned.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    cleaned["word_count"] = cleaned["text"].str.split().str.len()

    eda_stats = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(cleaned)),
        "dedup_rows": int(len(dedup_df)),
        "null_rows": null_rows,
        "empty_rows": empty_rows,
        "dup_texts": dup_texts,
        "mean_words": float(cleaned["word_count"].mean()),
        "median_words": float(cleaned["word_count"].median()),
        "max_words": int(cleaned["word_count"].max()),
        "p99_words": int(np.percentile(cleaned["word_count"], 99)),
    }
    return cleaned, dedup_df, eda_stats, is_fallback


# ---------------- Model Suite Training ----------------
def _align_probs(raw_probs, model_classes):
    """Map model probabilities onto canonical CLASS_LIST [0..5]."""
    aligned = np.zeros(len(CLASS_LIST), dtype=float)
    for idx, cls in enumerate(model_classes):
        cls_int = int(cls)
        if 0 <= cls_int < len(CLASS_LIST) and idx < len(raw_probs):
            aligned[cls_int] = float(raw_probs[idx])
    total = aligned.sum()
    if total > 0:
        aligned /= total
    return aligned


def _predict_probs_matrix(vec, clf, texts):
    """Vectorized probability extraction aligned to CLASS_LIST."""
    X = vec.transform(texts)
    if hasattr(clf, "predict_proba"):
        raw = clf.predict_proba(X)
    elif hasattr(clf, "decision_function"):
        scores = np.asarray(clf.decision_function(X), dtype=float)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores -= scores.max(axis=1, keepdims=True)
        ex = np.exp(scores)
        raw = ex / ex.sum(axis=1, keepdims=True)
    else:
        preds = clf.predict(X)
        raw = np.zeros((len(texts), len(clf.classes_)), dtype=float)
        cls_to_idx = {c: i for i, c in enumerate(clf.classes_)}
        for r, p in enumerate(preds):
            raw[r, cls_to_idx.get(p, 0)] = 1.0

    aligned = np.zeros((len(texts), len(CLASS_LIST)), dtype=float)
    for idx, cls in enumerate(clf.classes_):
        cls_int = int(cls)
        if 0 <= cls_int < len(CLASS_LIST):
            aligned[:, cls_int] = raw[:, idx]
    row_sums = aligned.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return aligned / row_sums


@st.cache_resource(show_spinner="Training emotion classifiersâ€¦")
def train_model_suite(df_dedup, max_samples=MAX_TRAIN_SAMPLES):
    """
    Train and evaluate two balanced SGD classifiers on the same stratified split:
      1) tfidf_sgd: TF-IDF (12k, 1-2 n-grams) + SGDClassifier(loss='log_loss')
      2) hash_sgd:  HashingVectorizer (2^16, 1-2 n-grams) + SGDClassifier(loss='log_loss')
    Uses .fit() with class_weight='balanced' (compatible with scikit-learn >= 1.3).
    """
    n_avail = len(df_dedup)
    if n_avail > max_samples:
        df_sample, _ = train_test_split(
            df_dedup,
            train_size=max_samples,
            stratify=df_dedup["label"],
            random_state=42,
        )
    else:
        df_sample = df_dedup.copy()

    texts = df_sample["text"].tolist()
    y = df_sample["label"].values
    unique_cls = np.unique(y)
    can_stratify = len(unique_cls) >= 2 and np.min(np.bincount(y)[unique_cls]) >= 2

    if len(texts) >= 12 and can_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            texts, y, test_size=0.2, stratify=y, random_state=42
        )
    else:
        X_train, X_test, y_train, y_test = texts, texts, y, y

    suite = {"models": {}, "train_rows": len(X_train), "test_rows": len(X_test)}

    # Edge case: single class fallback
    if len(np.unique(y_train)) < 2:
        vec_d = HashingVectorizer(n_features=2**12, alternate_sign=False)
        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(vec_d.transform(X_train), y_train)
        entry = {
            "label": "Dummy Fallback",
            "vec": vec_d,
            "clf": dummy,
            "accuracy": 1.0,
            "macro_f1": 1.0,
            "weighted_f1": 1.0,
            "train_time": 0.0,
            "cm": confusion_matrix(y_test, dummy.predict(vec_d.transform(X_test)), labels=CLASS_LIST),
            "report": {},
            "feature_space": "N/A",
            "explainable": False,
        }
        suite["models"]["tfidf_sgd"] = entry
        suite["models"]["hash_sgd"] = entry
        return suite

    # Model 1: TF-IDF + SGD (log_loss, balanced) â€” primary, explainable
    t0 = time.perf_counter()
    tfidf = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xtr_tf = tfidf.fit_transform(X_train)
    Xte_tf = tfidf.transform(X_test)
    clf_tf = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=1000,
        tol=1e-3,
        random_state=42,
        class_weight="balanced",
    )
    clf_tf.fit(Xtr_tf, y_train)
    pred_tf = clf_tf.predict(Xte_tf)
    t_tf = time.perf_counter() - t0

    # Extract top predictive terms per class
    feat_names = tfidf.get_feature_names_out()
    top_keywords = {}
    if hasattr(clf_tf, "coef_") and clf_tf.coef_.shape[0] == len(clf_tf.classes_):
        for idx, cls in enumerate(clf_tf.classes_):
            order = np.argsort(clf_tf.coef_[idx])[-15:][::-1]
            top_keywords[int(cls)] = [
                (str(feat_names[j]), float(clf_tf.coef_[idx, j])) for j in order
            ]

    suite["models"]["tfidf_sgd"] = {
        "label": "TF-IDF + SGD (Recommended)",
        "short_label": "TF-IDF + SGD",
        "vec": tfidf,
        "clf": clf_tf,
        "accuracy": float(accuracy_score(y_test, pred_tf)),
        "macro_f1": float(f1_score(y_test, pred_tf, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred_tf, average="weighted", zero_division=0)),
        "train_time": float(t_tf),
        "cm": confusion_matrix(y_test, pred_tf, labels=CLASS_LIST),
        "report": classification_report(
            y_test, pred_tf, labels=CLASS_LIST, target_names=EMOTION_NAMES,
            output_dict=True, zero_division=0
        ),
        "feature_space": f"{len(feat_names):,} n-grams",
        "explainable": True,
        "top_keywords": top_keywords,
    }

    # Model 2: HashingVectorizer + SGD (log_loss, balanced) â€” fixed-memory streaming baseline
    t0 = time.perf_counter()
    hvec = HashingVectorizer(n_features=2**16, alternate_sign=False, ngram_range=(1, 2))
    Xtr_h = hvec.transform(X_train)
    Xte_h = hvec.transform(X_test)
    clf_h = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=1000,
        tol=1e-3,
        random_state=42,
        class_weight="balanced",
    )
    clf_h.fit(Xtr_h, y_train)
    pred_h = clf_h.predict(Xte_h)
    t_h = time.perf_counter() - t0

    suite["models"]["hash_sgd"] = {
        "label": "Hashing + SGD (Memory-Efficient)",
        "short_label": "Hashing + SGD",
        "vec": hvec,
        "clf": clf_h,
        "accuracy": float(accuracy_score(y_test, pred_h)),
        "macro_f1": float(f1_score(y_test, pred_h, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred_h, average="weighted", zero_division=0)),
        "train_time": float(t_h),
        "cm": confusion_matrix(y_test, pred_h, labels=CLASS_LIST),
        "report": classification_report(
            y_test, pred_h, labels=CLASS_LIST, target_names=EMOTION_NAMES,
            output_dict=True, zero_division=0
        ),
        "feature_space": "65,536 hashed buckets",
        "explainable": False,
        "top_keywords": {},
    }
    return suite



# ---------------- Initialize Data & Models ----------------
df_clean, df_dedup, eda_stats, is_fallback = load_dataset(CSV_PATH)
model_suite = train_model_suite(df_dedup)
sim_index = build_similarity_index(df_dedup)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown('<div class="sb-brand">ðŸ§  Emotion Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">6-Class NLP Emotion Intelligence</div>', unsafe_allow_html=True)

    nav = st.radio(
        "Navigation",
        NAV_ITEMS,
        key="nav_radio",
        label_visibility="collapsed",
    )

    st.divider()
    model_choice = st.selectbox(
        "Active Classifier",
        options=["tfidf_sgd", "hash_sgd"],
        format_func=lambda k: model_suite["models"][k]["label"],
        key="active_model_key",
        help="Switch live between explainable TF-IDF + SGD and fixed-memory Hashing + SGD.",
    )
    active_model = model_suite["models"][model_choice]

    st.caption(
        f"**Dataset:** {eda_stats['raw_rows']:,} rows  \n"
        f"**Accuracy:** {active_model['accuracy'] * 100:.1f}%  \n"
        f"**Macro F1:** {active_model['macro_f1']:.3f}"
    )

    st.divider()
    st.markdown(
        f'<div class="sb-footer">{esc(AUTHOR_TEXT)}<br>'
        f'<a href="{AUTHOR_LINK}" target="_blank">github.com/BlacklegCODE â†—</a></div>',
        unsafe_allow_html=True,
    )

if is_fallback:
    st.info(
        f"`{CSV_PATH}` was not found or had fewer than 6 rows, so Emotion Studio loaded a built-in demo sample.",
        icon="â„¹ï¸",
    )

# Shared Page Header
st.markdown(
    """
    <div class="hero-banner">
        <p class="hero-title">Emotion Studio</p>
        <p class="hero-sub">Classify text across six emotions with balanced SGD models, live word-weight explainability, batch CSV scoring, and SVD/LDA diagnostics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
            )
            fig_t.update_xaxes(title="Prediction #", dtick=1)
            st.plotly_chart(fig_t, width="stretch")

    # Prediction history table + CSV export
    if st.session_state.pred_history:
        hist_df = pd.DataFrame(st.session_state.pred_history)
        with st.expander(f"Prediction History ({len(hist_df)} entries)", expanded=False):
            disp_hist = hist_df.copy()
            disp_hist["confidence_pct"] = disp_hist["confidence"] * 100.0
            st.dataframe(
                disp_hist[["ts", "emoji", "label_name", "confidence_pct", "model", "text"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "ts": "Timestamp",
                    "emoji": st.column_config.TextColumn("", width="small"),
                    "label_name": "Emotion",
                    "confidence_pct": st.column_config.ProgressColumn(
                        "Confidence", format="%.1f%%", min_value=0, max_value=100
                    ),
                    "model": "Model",
                    "text": "Input Text",
                },
            )
            b1, b2 = st.columns([3, 1])
            with b1:
                st.download_button(
                    "Download predictions (CSV)",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_history.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with b2:
                st.button("Clear History", on_click=clear_history, width="stretch")
                
