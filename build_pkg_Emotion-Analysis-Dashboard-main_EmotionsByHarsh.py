# EmotionsByHarsh.py — Emotion Studio v2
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
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSV_PATH = "emotions.csv.gz"
AUTHOR_TEXT = "Code Author — Harsh Raundal"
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
    0: "😢",
    1: "😄",
    2: "😍",
    3: "😡",
    4: "😨",
    5: "😲",
}
COLOR_MAP = {
    0: "#60A5FA",  # Sadness — cool sky blue
    1: "#34D399",  # Joy — emerald
    2: "#F472B6",  # Love — soft rose
    3: "#F87171",  # Anger — coral red
    4: "#A78BFA",  # Fear — soft violet
    5: "#FBBF24",  # Surprise — warm amber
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


@st.cache_resource(show_spinner="Training emotion classifiers…")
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

    # Model 1: TF-IDF + SGD (log_loss, balanced) — primary, explainable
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

    # Model 2: HashingVectorizer + SGD (log_loss, balanced) — fixed-memory streaming baseline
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


# ---------------- Word-Level Explainability ----------------
def explain_prediction(model_entry, text, pred_label):
    """
    Returns (contrib_df, meta_dict).
    - TF-IDF + SGD: exact matrix-vector dot-product terms (x_i * w_{c,i}) + intercept b_c.
    - Hashing + SGD: leave-one-token-out probability delta for unique words.
    """
    vec = model_entry["vec"]
    clf = model_entry["clf"]

    if model_entry.get("explainable") and hasattr(vec, "get_feature_names_out") and hasattr(clf, "coef_"):
        cls_arr = list(clf.classes_)
        if pred_label not in cls_arr:
            return pd.DataFrame(), {}
        row_idx = cls_arr.index(pred_label)
        xq = vec.transform([text])
        nz = xq.nonzero()[1]
        if len(nz) == 0:
            return pd.DataFrame(), {"method": "dot_product", "bias": float(clf.intercept_[row_idx]), "raw_z": float(clf.intercept_[row_idx])}

        feat_names = vec.get_feature_names_out()
        rows = []
        dot_sum = 0.0
        for col in nz:
            x_val = float(xq[0, col])
            w_val = float(clf.coef_[row_idx, col])
            prod = x_val * w_val
            dot_sum += prod
            rows.append({
                "Term": str(feat_names[col]),
                "TF-IDF (xᵢ)": round(x_val, 4),
                "Weight (wᵢ)": round(w_val, 4),
                "Contribution (xᵢ·wᵢ)": round(prod, 4),
            })
        bias = float(clf.intercept_[row_idx])
        cdf = pd.DataFrame(rows)
        cdf["abs_c"] = cdf["Contribution (xᵢ·wᵢ)"].abs()
        cdf = cdf.sort_values("abs_c", ascending=False).head(12).drop(columns=["abs_c"]).reset_index(drop=True)
        return cdf, {"method": "dot_product", "bias": bias, "raw_z": dot_sum + bias, "dot_sum": dot_sum}

    # Perturbation fallback for HashingVectorizer (stateless)
    tokens = text.split()
    unique_toks = list(dict.fromkeys([t for t in tokens if len(t) > 1]))[:18]
    if not unique_toks:
        return pd.DataFrame(), {"method": "perturbation"}
    base_prob = float(_predict_probs_matrix(vec, clf, [text])[0, pred_label])
    variants = [" ".join([t for t in tokens if t != target]) or " " for target in unique_toks]
    var_probs = _predict_probs_matrix(vec, clf, variants)[:, pred_label]
    rows = []
    for tok, vp in zip(unique_toks, var_probs):
        rows.append({
            "Term": tok,
            "Without Word Prob": round(float(vp), 4),
            "Contribution (Δp)": round(base_prob - float(vp), 4),
        })
    cdf = pd.DataFrame(rows)
    cdf["abs_c"] = cdf["Contribution (Δp)"].abs()
    cdf = cdf.sort_values("abs_c", ascending=False).head(12).drop(columns=["abs_c"]).reset_index(drop=True)
    return cdf, {"method": "perturbation", "base_prob": base_prob}


# ---------------- Fast Cached Similarity Search ----------------
@st.cache_resource(show_spinner=False)
def build_similarity_index(df_dedup, per_class_cap=2500, max_features=4500):
    """Precompute a deduplicated TF-IDF pool per emotion for sub-10ms lookups."""
    pools = {}
    all_sample_texts = []
    for cls in CLASS_LIST:
        sub = df_dedup[df_dedup["label"] == cls]["text"].astype(str)
        if len(sub) > per_class_cap:
            sub = sub.sample(per_class_cap, random_state=42)
        t_list = sub.tolist()
        pools[int(cls)] = t_list
        all_sample_texts.extend(t_list)

    svec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
    if all_sample_texts:
        svec.fit(all_sample_texts)
    else:
        svec.fit(["placeholder"])

    matrices = {
        cls: svec.transform(t_list) if t_list else None
        for cls, t_list in pools.items()
    }
    return svec, pools, matrices


def find_similar_examples(sim_index, query, target_label, k=4):
    svec, pools, matrices = sim_index
    texts = pools.get(int(target_label), [])
    mat = matrices.get(int(target_label))
    if not texts or mat is None or not query.strip():
        return []
    q_vec = svec.transform([query])
    sims = cosine_similarity(q_vec, mat)[0]
    order = np.argsort(-sims)
    results = []
    q_norm = query.strip().lower()
    for idx in order:
        cand = texts[int(idx)]
        if cand.strip().lower() == q_norm:
            continue
        results.append((cand, float(sims[int(idx)]) * 100.0))
        if len(results) >= k:
            break
    return results


# ---------------- SVD & LDA 2D Projections ----------------
@st.cache_data(show_spinner="Computing 2D SVD & LDA projections…")
def compute_projections(df_dedup, per_class=300):
    """Compute unsupervised TruncatedSVD (2D) and supervised LDA (2D on SVD-50)."""
    parts = []
    for cls in CLASS_LIST:
        g = df_dedup[df_dedup["label"] == cls]
        if len(g) == 0:
            continue
        parts.append(g.sample(min(len(g), per_class), random_state=42))
    if not parts:
        return pd.DataFrame(), 0.0, 0.0, 0.0

    sub = pd.concat(parts, ignore_index=True)
    texts = sub["text"].astype(str).tolist()
    y = sub["label"].astype(int).values
    if len(np.unique(y)) < 3 or len(sub) < 10:
        return pd.DataFrame(), 0.0, 0.0, 0.0

    v_proj = TfidfVectorizer(max_features=3000, stop_words="english", sublinear_tf=True)
    X_sparse = v_proj.fit_transform(texts)
    max_rank = max(2, min(X_sparse.shape[0] - 1, X_sparse.shape[1] - 1))

    svd2 = TruncatedSVD(n_components=2, random_state=42)
    coords_svd = svd2.fit_transform(X_sparse)
    svd2_var = float(svd2.explained_variance_ratio_.sum() * 100.0)

    n_mid = min(50, max_rank)
    svd_mid = TruncatedSVD(n_components=n_mid, random_state=42)
    X_mid = svd_mid.fit_transform(X_sparse)
    svd_mid_var = float(svd_mid.explained_variance_ratio_.sum() * 100.0)

    n_lda = min(2, len(np.unique(y)) - 1)
    lda = LinearDiscriminantAnalysis(n_components=n_lda)
    coords_lda = lda.fit_transform(X_mid, y)
    lda_var = float(lda.explained_variance_ratio_.sum() * 100.0) if hasattr(lda, "explained_variance_ratio_") else 0.0

    proj_df = pd.DataFrame({
        "svd1": coords_svd[:, 0],
        "svd2": coords_svd[:, 1],
        "lda1": coords_lda[:, 0],
        "lda2": coords_lda[:, 1] if coords_lda.shape[1] > 1 else np.zeros(len(sub)),
        "label": y,
        "emotion": [EMOTION_MAP[c].capitalize() for c in y],
        "preview": [t[:95] + ("…" if len(t) > 95 else "") for t in texts],
    })
    return proj_df, svd2_var, svd_mid_var, lda_var


# ---------------- Initialize Data & Models ----------------
df_clean, df_dedup, eda_stats, is_fallback = load_dataset(CSV_PATH)
model_suite = train_model_suite(df_dedup)
sim_index = build_similarity_index(df_dedup)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown('<div class="sb-brand">🧠 Emotion Studio</div>', unsafe_allow_html=True)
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
        f'<a href="{AUTHOR_LINK}" target="_blank">github.com/BlacklegCODE ↗</a></div>',
        unsafe_allow_html=True,
    )

if is_fallback:
    st.info(
        f"`{CSV_PATH}` was not found or had fewer than 6 rows, so Emotion Studio loaded a built-in demo sample.",
        icon="ℹ️",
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


# =====================================================================
# PAGE 1: OVERVIEW
# =====================================================================
if nav == "Overview":
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dataset Rows", f"{eda_stats['raw_rows']:,}", border=True)
    k2.metric("Unique Text Pairs", f"{eda_stats['dedup_rows']:,}", border=True)
    k3.metric("Emotion Classes", f"{len(CLASS_LIST)}", border=True)
    k4.metric(
        f"Test Accuracy ({active_model['short_label']})",
        f"{active_model['accuracy'] * 100:.2f}%",
        border=True,
    )

    st.markdown("#### Six-Emotion Taxonomy")
    counts_ser = df_clean["label"].value_counts().reindex(CLASS_LIST).fillna(0).astype(int)
    pills_html = ['<div class="pill-row">']
    for k in CLASS_LIST:
        share = (counts_ser[k] / max(1, len(df_clean))) * 100.0
        pills_html.append(
            f'<span class="emo-pill">'
            f'<span class="emo-dot" style="background:{COLOR_MAP[k]};"></span>'
            f'{EMOJI_MAP[k]} {EMOTION_MAP[k].capitalize()} '
            f'<span style="color:#94A3B8;font-weight:500;">{share:.1f}%</span>'
            f'</span>'
        )
    pills_html.append("</div>")
    st.markdown("".join(pills_html), unsafe_allow_html=True)

    st.markdown("#### Explore Modules")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        with st.container(border=True):
            st.markdown("##### Live Analyzer")
            st.write("Test individual sentences with a confidence gauge, full 6-class probabilities, word-level dot-product explanations, similar examples, and a live timeline.")
            st.button("Open Live Analyzer →", key="ql_live", on_click=set_nav, args=("Live Analyzer",), type="primary", width="stretch")
    with r1c2:
        with st.container(border=True):
            st.markdown("##### Batch Analyzer (New)")
            st.write("Paste multiple sentences or upload a CSV file to classify thousands of entries at once, inspect charts, and export annotated predictions.")
            st.button("Open Batch Analyzer →", key="ql_batch", on_click=set_nav, args=("Batch Analyzer",), width="stretch")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        with st.container(border=True):
            st.markdown("##### Model Lab (New)")
            st.write("Compare TF-IDF + SGD vs. Hashing + SGD, explore the confusion matrix, visualize 2D TruncatedSVD vs. LDA clusters, and inspect top keywords.")
            st.button("Open Model Lab →", key="ql_lab", on_click=set_nav, args=("Model Lab",), width="stretch")
    with r2c2:
        with st.container(border=True):
            st.markdown("##### Dataset Analytics")
            st.write("Audit class imbalance, nulls, duplicates, and word-count distributions across the full corpus with downloadable CSV summaries.")
            st.button("Open Dataset Analytics →", key="ql_stats", on_click=set_nav, args=("Dataset Analytics",), width="stretch")


# =====================================================================
# PAGE 2: LIVE ANALYZER (all original features + explainability)
# =====================================================================
elif nav == "Live Analyzer":
    st.subheader("Live Emotion Analyzer")
    st.caption(f"Active model: **{active_model['label']}** · Balanced `SGDClassifier(loss=\"log_loss\")`")

    st.markdown("**Quick sample inputs:**")
    sample_cols = st.columns(6)
    for idx, cls in enumerate(CLASS_LIST):
        with sample_cols[idx]:
            st.button(
                f"{EMOJI_MAP[cls]} {EMOTION_MAP[cls].capitalize()}",
                key=f"sample_btn_{cls}",
                on_click=set_sample_text,
                args=(SAMPLE_PROMPTS[cls],),
                width="stretch",
            )

    user_text = st.text_area(
        "Enter a sentence or short paragraph",
        height=120,
        key="input_text",
        placeholder="e.g., i am really excited and grateful for how smoothly today went",
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.0, 1.0], vertical_alignment="bottom")
    with ctrl1:
        thresh = st.slider(
            "Confidence threshold (predictions below this are flagged as uncertain)",
            min_value=0.15,
            max_value=0.85,
            value=0.35,
            step=0.05,
        )
    with ctrl2:
        k_similar = st.selectbox("Similar examples", options=[3, 5, 8], index=0)
    with ctrl3:
        analyze_clicked = st.button("Analyze Emotion", type="primary", width="stretch")

    if analyze_clicked:
        cleaned_input = user_text.strip()
        if not cleaned_input:
            st.warning("Enter a sentence first before analyzing.")
        else:
            probs = _predict_probs_matrix(active_model["vec"], active_model["clf"], [cleaned_input])[0]
            lab = int(np.argmax(probs))
            name = EMOTION_MAP[lab]
            emoji = EMOJI_MAP[lab]
            conf = float(probs[lab])
            intensity = int(round(conf * 100))

            st.session_state.last_result = {
                "text": cleaned_input,
                "label": lab,
                "label_name": name,
                "emoji": emoji,
                "probs": probs.tolist(),
                "confidence": conf,
                "intensity": intensity,
                "model_key": model_choice,
                "model_name": active_model["short_label"],
            }
            st.session_state.pred_history.append({
                "text": cleaned_input,
                "label": lab,
                "label_name": name,
                "emoji": emoji,
                "confidence": conf,
                "intensity": intensity,
                "model": active_model["short_label"],
                "ts": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            st.session_state.timeline.append({
                "ts": pd.Timestamp.now(),
                "label": lab,
                "emotion": name.capitalize(),
                "emoji": emoji,
                "conf": conf,
                "intensity": intensity,
            })
            if len(st.session_state.timeline) > MAX_TIMELINE:
                st.session_state.timeline = st.session_state.timeline[-MAX_TIMELINE:]

    res = st.session_state.last_result
    if res is not None:
        lab = res["label"]
        name = res["label_name"]
        emoji = res["emoji"]
        conf = res["confidence"]
        probs = np.array(res["probs"])
        emo_color = COLOR_MAP[lab]

        if conf < thresh:
            st.warning(
                f"Low confidence (**{conf * 100:.1f}%**, below threshold **{thresh * 100:.0f}%**) — label hidden. "
                f"Try adding more context or lowering the threshold slider."
            )
        else:
            st.markdown(
                f"""
                <div class="result-card" style="background:{BG_TINT_MAP[lab]}; border-left:5px solid {emo_color};">
                    <div class="result-emoji">{emoji}</div>
                    <div class="result-meta">
                        <span class="result-kicker">Predicted Emotion · {esc(res['model_name'])}</span>
                        <span class="result-label" style="color:{emo_color};">{esc(name.upper())}</span>
                        <span class="result-detail">Confidence: <strong>{conf * 100:.1f}%</strong> &nbsp;|&nbsp; Words: <strong>{len(res['text'].split())}</strong></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Side-by-side Gauge + 6-Class Probability Bar Chart
        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                fig_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=round(conf * 100, 1),
                        number=dict(suffix="%", font=dict(color="#F8FAFC", size=38)),
                        title=dict(text=f"{name.upper()} Confidence" if conf >= thresh else "Top Class Confidence"),
                        gauge=dict(
                            axis=dict(range=[0, 100], tickcolor="#64748B", tickfont=dict(color="#94A3B8")),
                            bar=dict(color=emo_color if conf >= thresh else "#64748B"),
                            bgcolor="#0F172A",
                            borderwidth=1,
                            bordercolor="#243044",
                            steps=[
                                dict(range=[0, thresh * 100], color="rgba(248, 113, 113, 0.14)"),
                                dict(range=[thresh * 100, 70], color="rgba(251, 191, 36, 0.10)"),
                                dict(range=[70, 100], color="rgba(52, 211, 153, 0.12)"),
                            ],
                            threshold=dict(line=dict(color="#F8FAFC", width=3), thickness=0.8, value=thresh * 100),
                        ),
                    )
                )
                style_fig(fig_g, height=290, margin=dict(l=24, r=24, t=54, b=12))
                st.plotly_chart(fig_g, width="stretch")

        with c_right:
            with st.container(border=True):
                prob_df = pd.DataFrame({
                    "Emotion": [f"{EMOJI_MAP[k]} {EMOTION_MAP[k].capitalize()}" for k in CLASS_LIST],
                    "Probability": probs * 100.0,
                    "Color": EMOTION_COLORS,
                }).sort_values("Probability", ascending=True)
                fig_p = go.Figure(
                    go.Bar(
                        x=prob_df["Probability"],
                        y=prob_df["Emotion"],
                        orientation="h",
                        marker_color=prob_df["Color"],
                        text=[f"{v:.1f}%" for v in prob_df["Probability"]],
                        textposition="outside",
                        hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
                    )
                )
                style_fig(fig_p, title="6-Class Probability Breakdown", height=290, margin=dict(l=14, r=42, t=42, b=24))
                fig_p.update_xaxes(range=[0, min(115, max(100, float(prob_df["Probability"].max()) + 16))], title="Probability (%)")
                st.plotly_chart(fig_p, width="stretch")

        # Word-level Explainability ("Why This Emotion?")
        with st.container(border=True):
            st.markdown("##### Why This Emotion? — Token Contribution Breakdown")
            contrib_df, meta = explain_prediction(
                model_suite["models"][res["model_key"]],
                res["text"],
                lab,
            )
            if not contrib_df.empty:
                val_col = "Contribution (xᵢ·wᵢ)" if meta.get("method") == "dot_product" else "Contribution (Δp)"
                plot_cdf = contrib_df.sort_values(val_col, ascending=True)
                bar_colors = ["#34D399" if v >= 0 else "#F87171" for v in plot_cdf[val_col]]
                fig_ex = go.Figure(
                    go.Bar(
                        x=plot_cdf[val_col],
                        y=plot_cdf["Term"],
                        orientation="h",
                        marker_color=bar_colors,
                        hovertemplate="<b>%{y}</b><br>Impact: %{x:+.4f}<extra></extra>",
                    )
                )
                title_ex = (
                    f"Matrix-Vector Dot Product Terms for '{name.capitalize()}' (green pushes toward, red pushes away)"
                    if meta.get("method") == "dot_product"
                    else f"Word Removal Probability Impact (Δp) for '{name.capitalize()}'"
                )
                style_fig(fig_ex, title=title_ex, height=max(240, 26 * len(plot_cdf) + 80), margin=dict(l=18, r=24, t=44, b=28))
                st.plotly_chart(fig_ex, width="stretch")

                with st.expander("View exact math table"):
                    if meta.get("method") == "dot_product":
                        st.markdown(
                            f"Linear score formula: $z = \\mathbf{{w}} \\cdot \\mathbf{{x}} + b$  "
                            f"→ **Dot product:** `{meta['dot_sum']:+.4f}` &nbsp;|&nbsp; **Bias (b):** `{meta['bias']:+.4f}` &nbsp;|&nbsp; **Raw score (z):** `{meta['raw_z']:+.4f}`"
                        )
                    st.dataframe(contrib_df, hide_index=True, width="stretch")
            else:
                st.caption("No vocabulary terms from this input matched the trained feature space.")

        # Similar examples from cached pool
        with st.container(border=True):
            st.markdown(f"##### Similar Dataset Examples ({EMOJI_MAP[lab]} {name.capitalize()})")
            sims = find_similar_examples(sim_index, res["text"], lab, k=k_similar)
            if sims:
                for sent, score in sims:
                    st.markdown(
                        f'<div class="example-item">{esc(sent)}'
                        f'<div class="example-meta">Cosine similarity: {score:.1f}%</div></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No close matches found for this sentence.")

    # Real-time prediction timeline
    if st.session_state.timeline:
        with st.container(border=True):
            df_tl = pd.DataFrame(st.session_state.timeline)
            df_tl["ts_str"] = pd.to_datetime(df_tl["ts"]).dt.strftime("%H:%M:%S")
            df_tl["step"] = np.arange(1, len(df_tl) + 1)
            fig_t = go.Figure()
            fig_t.add_trace(
                go.Scatter(
                    x=df_tl["step"],
                    y=df_tl["label"],
                    mode="lines+markers",
                    line=dict(color="#475569", width=2),
                    marker=dict(
                        size=(9 + df_tl["conf"] * 12).tolist(),
                        color=[COLOR_MAP[int(c)] for c in df_tl["label"]],
                        line=dict(color="#0B1120", width=1.5),
                    ),
                    customdata=np.stack(
                        [df_tl["ts_str"], df_tl["emotion"], df_tl["emoji"], df_tl["conf"] * 100],
                        axis=1,
                    ),
                    hovertemplate=(
                        "<b>#%{x} · %{customdata[0]}</b><br>"
                        "Emotion: %{customdata[2]} %{customdata[1]}<br>"
                        "Confidence: %{customdata[3]:.1f}%<extra></extra>"
                    ),
                )
            )
            style_fig(fig_t, title="Session Predictions Timeline (last 40)", height=280)
            fig_t.update_yaxes(
                tickmode="array",
                tickvals=list(CLASS_LIST),
                ticktext=[f"{EMOJI_MAP[k]} {EMOTION_MAP[k].capitalize()}" for k in CLASS_LIST],
                range=[-0.5, 5.5],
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


# =====================================================================
# PAGE 3: BATCH ANALYZER (NEW FEATURE)
# =====================================================================
elif nav == "Batch Analyzer":
    st.subheader("Batch Emotion Analyzer")
    st.write("Score dozens of reviews, comments, or journal entries in one click and export the annotated CSV.")

    batch_thresh = st.slider("Flag predictions below confidence", 0.15, 0.85, 0.35, 0.05, key="batch_thresh")
    tab_paste, tab_csv = st.tabs(["Paste Multiple Lines", "Upload CSV File"])

    texts_to_score = None
    source_df = None
    text_col_name = "text"

    with tab_paste:
        default_batch = "\n".join([
            "i am so happy we finally solved that tricky bug",
            "feeling nervous about tomorrow's viva presentation",
            "i love how supportive my classmates have been",
            "this constant delay is really frustrating and unfair",
            "wow i never expected our app to work that fast",
            "i feel a little down and homesick today",
        ])
        pasted = st.text_area(
            "One sentence per line",
            value=default_batch,
            height=190,
            key="batch_paste_area",
        )
        if st.button("Run Batch Analysis", type="primary", key="btn_run_paste"):
            lines = [ln.strip() for ln in pasted.splitlines() if ln.strip()]
            if not lines:
                st.warning("Paste at least one non-empty line.")
            else:
                texts_to_score = lines[:MAX_BATCH_ROWS]
                source_df = pd.DataFrame({"text": texts_to_score})

    with tab_csv:
        uploaded = st.file_uploader("Upload a CSV file (max 5,000 rows processed)", type=["csv"])
        if uploaded is not None:
            try:
                up_df = pd.read_csv(uploaded, encoding="utf-8")
            except UnicodeDecodeError:
                uploaded.seek(0)
                up_df = pd.read_csv(uploaded, encoding="latin-1")
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
                up_df = None

            if up_df is not None and not up_df.empty:
                candidate_cols = list(up_df.columns)
                default_idx = 0
                for i, c in enumerate(candidate_cols):
                    if c.lower() in {"text", "review", "sentence", "comment", "message", "content"}:
                        default_idx = i
                        break
                text_col_name = st.selectbox("Select text column", candidate_cols, index=default_idx)
                st.caption(f"Loaded **{len(up_df):,}** rows · Previewing first 3 rows:")
                st.dataframe(up_df.head(3), hide_index=True, width="stretch")

                if st.button("Classify CSV Rows", type="primary", key="btn_run_csv"):
                    if len(up_df) > MAX_BATCH_ROWS:
                        st.info(f"Processing the first **{MAX_BATCH_ROWS:,}** rows for responsive performance.")
                        up_df = up_df.head(MAX_BATCH_ROWS).copy()
                    else:
                        up_df = up_df.copy()
                    texts_to_score = up_df[text_col_name].fillna("").astype(str).tolist()
                    source_df = up_df

    if texts_to_score is not None and source_df is not None:
        probs_mat = _predict_probs_matrix(active_model["vec"], active_model["clf"], texts_to_score)
        pred_ids = np.argmax(probs_mat, axis=1)
        pred_confs = probs_mat[np.arange(len(texts_to_score)), pred_ids]

        out_df = source_df.copy()
        out_df["predicted_label"] = pred_ids
        out_df["predicted_emotion"] = [EMOTION_MAP[int(c)].capitalize() for c in pred_ids]
        out_df["emoji"] = [EMOJI_MAP[int(c)] for c in pred_ids]
        out_df["confidence_pct"] = np.round(pred_confs * 100.0, 2)
        out_df["status"] = ["Uncertain" if c < batch_thresh else "Confident" for c in pred_confs]
        st.session_state["last_batch_df"] = out_df

    if "last_batch_df" in st.session_state:
        bdf = st.session_state["last_batch_df"]
        st.divider()
        dominant = bdf["predicted_emotion"].value_counts().idxmax()
        low_conf_n = int((bdf["status"] == "Uncertain").sum())

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Rows Analyzed", f"{len(bdf):,}", border=True)
        b2.metric("Dominant Emotion", dominant, border=True)
        b3.metric("Avg Confidence", f"{bdf['confidence_pct'].mean():.1f}%", border=True)
        b4.metric("Flagged Uncertain", f"{low_conf_n:,}", border=True)

        bc1, bc2 = st.columns(2)
        with bc1:
            with st.container(border=True):
                dist = bdf["predicted_emotion"].value_counts().reindex(EMOTION_NAMES).fillna(0).astype(int)
                fig_bd = go.Figure(
                    go.Bar(
                        x=dist.index,
                        y=dist.values,
                        marker_color=EMOTION_COLORS,
                        hovertemplate="<b>%{x}</b><br>Rows: %{y}<extra></extra>",
                    )
                )
                style_fig(fig_bd, title="Predicted Emotion Distribution", height=300)
                st.plotly_chart(fig_bd, width="stretch")

        with bc2:
            with st.container(border=True):
                fig_bc = px.histogram(
                    bdf,
                    x="confidence_pct",
                    nbins=20,
                    color_discrete_sequence=["#6366F1"],
                )
                style_fig(fig_bc, title="Confidence Score Distribution (%)", height=300)
                fig_bc.update_xaxes(range=[0, 100], title="Confidence (%)")
                fig_bc.update_yaxes(title="Count")
                st.plotly_chart(fig_bc, width="stretch")

        st.markdown("##### Annotated Results")
        show_cols = [c for c in ["emoji", "predicted_emotion", "confidence_pct", "status"] if c in bdf.columns]
        extra_cols = [c for c in bdf.columns if c not in show_cols and c != "predicted_label"]
        st.dataframe(
            bdf[show_cols + extra_cols],
            hide_index=True,
            width="stretch",
            column_config={
                "emoji": st.column_config.TextColumn("", width="small"),
                "predicted_emotion": "Predicted Emotion",
                "confidence_pct": st.column_config.ProgressColumn(
                    "Confidence", format="%.1f%%", min_value=0, max_value=100
                ),
                "status": "Status",
            },
        )
        st.download_button(
            "Download annotated results (CSV)",
            data=bdf.to_csv(index=False).encode("utf-8"),
            file_name="batch_emotion_predictions.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )


# =====================================================================
# PAGE 4: MODEL LAB (NEW FEATURE — AIML Syllabus Showcase)
# =====================================================================
elif nav == "Model Lab":
    st.subheader("Model Lab — Evaluation & Dimensionality Reduction")
    st.caption(
        f"Evaluated on a shared stratified hold-out split: "
        f"**{model_suite['train_rows']:,} train** / **{model_suite['test_rows']:,} test** deduplicated sentences."
    )

    m_tf = model_suite["models"]["tfidf_sgd"]
    m_ha = model_suite["models"]["hash_sgd"]

    comp_df = pd.DataFrame([
        {
            "Model": m_tf["short_label"],
            "Accuracy": round(m_tf["accuracy"] * 100, 2),
            "Macro F1": round(m_tf["macro_f1"] * 100, 2),
            "Weighted F1": round(m_tf["weighted_f1"] * 100, 2),
            "Train Time (s)": round(m_tf["train_time"], 2),
            "Feature Space": m_tf["feature_space"],
            "Word Weights": "Exact (coef_)" if m_tf["explainable"] else "Perturbation",
        },
        {
            "Model": m_ha["short_label"],
            "Accuracy": round(m_ha["accuracy"] * 100, 2),
            "Macro F1": round(m_ha["macro_f1"] * 100, 2),
            "Weighted F1": round(m_ha["weighted_f1"] * 100, 2),
            "Train Time (s)": round(m_ha["train_time"], 2),
            "Feature Space": m_ha["feature_space"],
            "Word Weights": "Exact (coef_)" if m_ha["explainable"] else "Perturbation",
        },
    ])

    mc1, mc2 = st.columns([1.3, 1.0])
    with mc1:
        with st.container(border=True):
            st.markdown("##### Model Comparison")
            st.dataframe(comp_df, hide_index=True, width="stretch")
            st.caption("Notice how both models now run `SGDClassifier(loss='log_loss', class_weight='balanced')` via `.fit()` — fixing the v1 `loss='log'` silent fallback bug.")
    with mc2:
        with st.container(border=True):
            fig_cmp = go.Figure()
            for metric_name, clr in [("Accuracy", "#6366F1"), ("Macro F1", "#34D399"), ("Weighted F1", "#60A5FA")]:
                fig_cmp.add_trace(
                    go.Bar(
                        name=metric_name,
                        x=comp_df["Model"],
                        y=comp_df[metric_name],
                        marker_color=clr,
                        text=[f"{v:.1f}%" for v in comp_df[metric_name]],
                        textposition="outside",
                    )
                )
            style_fig(fig_cmp, title="Score Comparison (%)", height=255, show_legend=True, margin=dict(l=16, r=16, t=42, b=24))
            fig_cmp.update_layout(barmode="group", legend=dict(orientation="h", y=1.18, x=0.0))
            fig_cmp.update_yaxes(range=[0, 108])
            st.plotly_chart(fig_cmp, width="stretch")

    t_cm, t_svd, t_lda, t_kw = st.tabs([
        "Confusion Matrix & Metrics",
        "2D SVD (Unsupervised)",
        "2D LDA (Supervised)",
        "Top Keywords",
    ])

    with t_cm:
        normalize_cm = st.toggle("Normalize rows to recall (%)", value=True)
        cm = active_model["cm"].astype(float)
        if normalize_cm:
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            cm_plot = (cm / row_sums) * 100.0
            text_vals = [[f"{v:.1f}%" for v in row] for row in cm_plot]
            z_max = 100.0
            cb_title = "Recall %"
        else:
            cm_plot = cm
            text_vals = [[f"{int(v)}" for v in row] for row in cm_plot]
            z_max = float(cm_plot.max()) if cm_plot.size else 1.0
            cb_title = "Count"

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_plot,
                x=EMOTION_NAMES,
                y=EMOTION_NAMES,
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(color="#F8FAFC", size=12),
                colorscale=[[0.0, "#11192C"], [0.4, "#312E81"], [1.0, "#6366F1"]],
                zmin=0,
                zmax=z_max,
                colorbar=dict(title=cb_title),
                hovertemplate="True: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Value: %{text}<extra></extra>",
            )
        )
        style_fig(fig_cm, title=f"Confusion Matrix — {active_model['short_label']}", height=410)
        fig_cm.update_xaxes(title="Predicted Label")
        fig_cm.update_yaxes(title="True Label", autorange="reversed")
        st.plotly_chart(fig_cm, width="stretch")

        rep = active_model.get("report", {})
        if rep:
            rep_rows = []
            for ename in EMOTION_NAMES:
                r = rep.get(ename, {})
                rep_rows.append({
                    "Emotion": ename,
                    "Precision": round(r.get("precision", 0.0) * 100, 1),
                    "Recall": round(r.get("recall", 0.0) * 100, 1),
                    "F1-Score": round(r.get("f1-score", 0.0) * 100, 1),
                    "Support": int(r.get("support", 0)),
                })
            st.dataframe(
                pd.DataFrame(rep_rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "Precision": st.column_config.NumberColumn(format="%.1f%%"),
                    "Recall": st.column_config.NumberColumn(format="%.1f%%"),
                    "F1-Score": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )

    proj_df, svd2_var, svd_mid_var, lda_var = compute_projections(df_dedup)

    with t_svd:
        if proj_df.empty:
            st.info("Not enough classes/samples to compute 2D TruncatedSVD.")
        else:
            st.caption(
                f"Balanced sample of **{len(proj_df):,}** reviews reduced from **3,000 TF-IDF features → 2 components** "
                f"using `TruncatedSVD` (sparse-matrix cousin of PCA). Variance retained: **{svd2_var:.2f}%**."
            )
            fig_svd = px.scatter(
                proj_df,
                x="svd1",
                y="svd2",
                color="emotion",
                color_discrete_map=NAME_TO_COLOR,
                category_orders={"emotion": EMOTION_NAMES},
                hover_data={"preview": True, "svd1": ":.3f", "svd2": ":.3f", "emotion": True},
                opacity=0.72,
            )
            fig_svd.update_traces(marker=dict(size=6, line=dict(width=0)))
            style_fig(fig_svd, title="Unsupervised 2D Projection (TruncatedSVD / Sparse PCA)", height=450, show_legend=True)
            fig_svd.update_xaxes(title="SVD Component 1")
            fig_svd.update_yaxes(title="SVD Component 2")
            st.plotly_chart(fig_svd, width="stretch")
            st.info(
                "**Why do points overlap?** `TruncatedSVD` (like PCA) is *unsupervised* — it maximizes overall variance without seeing emotion labels. "
                "Sparse bag-of-words text spreads variance thinly across thousands of words, so 2 axes capture only a small slice."
            )

    with t_lda:
        if proj_df.empty:
            st.info("Not enough classes/samples to compute 2D LDA.")
        else:
            st.caption(
                f"Same **{len(proj_df):,}** reviews compressed to 50 SVD dimensions (**{svd_mid_var:.1f}%** variance) then projected with "
                f"`LinearDiscriminantAnalysis(n_components=2)`. Between-class separability captured in 2 axes: **{lda_var:.1f}%**."
            )
            fig_lda = px.scatter(
                proj_df,
                x="lda1",
                y="lda2",
                color="emotion",
                color_discrete_map=NAME_TO_COLOR,
                category_orders={"emotion": EMOTION_NAMES},
                hover_data={"preview": True, "lda1": ":.3f", "lda2": ":.3f", "emotion": True},
                opacity=0.75,
            )
            fig_lda.update_traces(marker=dict(size=6, line=dict(width=0)))
            style_fig(fig_lda, title="Supervised 2D Projection (SVD-50 → Linear Discriminant Analysis)", height=450, show_legend=True)
            fig_lda.update_xaxes(title="Linear Discriminant 1 (LD1)")
            fig_lda.update_yaxes(title="Linear Discriminant 2 (LD2)")
            st.plotly_chart(fig_lda, width="stretch")
            st.success(
                "**Compare with SVD!** Because LDA is *supervised*, it uses emotion labels to maximize separation *between* classes "
                "and minimize spread *within* each class. With $C = 6$ emotions, LDA produces up to $C - 1 = 5$ axes — here LD1 & LD2 already capture strong class grouping."
            )

    with t_kw:
        kw_map = m_tf.get("top_keywords", {})
        if not kw_map:
            st.info("Keyword weights are unavailable in fallback mode.")
        else:
            sel_kw_emo = st.selectbox(
                "Choose emotion to inspect top learned TF-IDF weights",
                options=list(CLASS_LIST),
                format_func=lambda k: f"{EMOJI_MAP[k]} {EMOTION_MAP[k].capitalize()}",
            )
            pairs = kw_map.get(int(sel_kw_emo), [])
            kw_df = pd.DataFrame(pairs, columns=["Term", "Weight"]).sort_values("Weight", ascending=True)
            fig_kw = go.Figure(
                go.Bar(
                    x=kw_df["Weight"],
                    y=kw_df["Term"],
                    orientation="h",
                    marker_color=COLOR_MAP[int(sel_kw_emo)],
                    hovertemplate="<b>%{y}</b><br>Coefficient w: %{x:.3f}<extra></extra>",
                )
            )
            style_fig(
                fig_kw,
                title=f"Top 15 Learned Terms — {EMOTION_MAP[int(sel_kw_emo)].capitalize()} (TF-IDF + SGD)",
                height=440,
            )
            fig_kw.update_xaxes(title="Learned Linear Weight (w)")
            st.plotly_chart(fig_kw, width="stretch")


# =====================================================================
# PAGE 5: EMOTION EXAMPLES (all original features + filter/shuffle)
# =====================================================================
elif nav == "Emotion Examples":
    st.subheader("Examples of Emotions")
    st.write("Select an emotion below to browse deduplicated dataset sentences, filter by keyword, or export.")

    emo_cols = st.columns(6)
    for idx, cls in enumerate(CLASS_LIST):
        with emo_cols[idx]:
            btn_type = "primary" if st.session_state.chosen_emo == int(cls) else "secondary"
            if st.button(
                f"{EMOJI_MAP[cls]} {EMOTION_MAP[cls].capitalize()}",
                key=f"emo_sel_{cls}",
                type=btn_type,
                width="stretch",
            ):
                st.session_state.chosen_emo = int(cls)
                st.rerun()

    chosen = int(st.session_state.chosen_emo)
    f1, f2, f3 = st.columns([2.2, 1.0, 0.8], vertical_alignment="bottom")
    with f1:
        kw_filter = st.text_input("Filter examples by keyword (optional)", placeholder="e.g., family, exam, rain")
    with f2:
        n_show = st.slider("Examples to show", min_value=5, max_value=50, value=10, step=5)
    with f3:
        st.button("Shuffle", on_click=shuffle_examples, width="stretch")

    pool_df = df_dedup[df_dedup["label"] == chosen].copy()
    if kw_filter.strip():
        pool_df = pool_df[pool_df["text"].str.contains(kw_filter.strip(), case=False, na=False, regex=False)]

    if pool_df.empty:
        st.info("No matching examples found. Try clearing the keyword filter.")
    else:
        shown_df = pool_df.sample(min(n_show, len(pool_df)), random_state=st.session_state.examples_seed)
        examples_list = shown_df["text"].astype(str).tolist()
        st.markdown(
            f"#### {EMOJI_MAP[chosen]} {EMOTION_MAP[chosen].upper()} "
            f"<span style='color:#94A3B8;font-size:0.9rem;font-weight:400;'>({len(pool_df):,} matching unique sentences)</span>",
            unsafe_allow_html=True,
        )
        for i, ex in enumerate(examples_list, start=1):
            wc = len(ex.split())
            st.markdown(
                f'<div class="example-item" style="border-left:3px solid {COLOR_MAP[chosen]};">'
                f'<strong>{i}.</strong> {esc(ex)}'
                f'<div class="example-meta">{wc} words</div></div>',
                unsafe_allow_html=True,
            )

        disp_df = pd.DataFrame({"example": examples_list})
        st.download_button(
            f"Download {EMOTION_MAP[chosen]} examples (CSV)",
            data=disp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"examples_{EMOTION_MAP[chosen]}.csv",
            mime="text/csv",
            width="stretch",
        )


# =====================================================================
# PAGE 6: DATASET ANALYTICS (all original features + richer EDA)
# =====================================================================
elif nav == "Dataset Analytics":
    st.subheader("Dataset Analytics & Exploratory Data Analysis")

    e1, e2, e3, e4, e5, e6 = st.columns(6)
    e1.metric("Total Rows", f"{eda_stats['raw_rows']:,}", border=True)
    e2.metric("Duplicate Texts", f"{eda_stats['dup_texts']:,}", border=True)
    e3.metric("Missing Values", f"{eda_stats['null_rows']:,}", border=True)
    e4.metric("Mean Words", f"{eda_stats['mean_words']:.1f}", border=True)
    e5.metric("Median Words", f"{eda_stats['median_words']:.0f}", border=True)
    e6.metric("Max Words", f"{eda_stats['max_words']:,}", border=True)

    counts = df_clean["label"].value_counts().reindex(CLASS_LIST).fillna(0).astype(int)
    counts_labels = [EMOTION_MAP[k].capitalize() for k in CLASS_LIST]
    max_c = int(counts.max())
    min_c = max(1, int(counts[counts > 0].min())) if (counts > 0).any() else 1
    st.caption(
        f"Class imbalance ratio (largest vs. smallest): **{max_c / min_c:.1f}×** — "
        "this is why our SGD classifiers use `class_weight=\"balanced\"` so minority classes like `surprise` are not ignored."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            fig_bar = go.Figure(
                go.Bar(
                    x=counts_labels,
                    y=counts.values,
                    marker_color=EMOTION_COLORS,
                    text=[f"{v:,}" for v in counts.values],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Count: %{y:,}<extra></extra>",
                )
            )
            style_fig(fig_bar, title="Emotion Counts", height=340, margin=dict(l=18, r=18, t=44, b=28))
            fig_bar.update_yaxes(range=[0, max_c * 1.15])
            st.plotly_chart(fig_bar, width="stretch")

    with c2:
        with st.container(border=True):
            fig_pie = go.Figure(
                go.Pie(
                    labels=counts_labels,
                    values=counts.values,
                    hole=0.48,
                    marker=dict(colors=EMOTION_COLORS, line=dict(color="#0B1120", width=2)),
                    textinfo="percent+label",
                    textfont=dict(color="#F8FAFC"),
                    hovertemplate="<b>%{label}</b><br>Count: %{value:,} (%{percent})<extra></extra>",
                )
            )
            style_fig(fig_pie, title="Class Distribution", height=340, show_legend=False)
            st.plotly_chart(fig_pie, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            wc_stats = (
                df_clean.groupby("label")["word_count"]
                .agg(avg_words="mean", median_words="median")
                .reindex(CLASS_LIST)
                .fillna(0)
                .reset_index()
            )
            wc_stats["emotion"] = wc_stats["label"].map(lambda k: EMOTION_MAP[k].capitalize())
            fig_wc = go.Figure(
                go.Bar(
                    x=wc_stats["emotion"],
                    y=wc_stats["avg_words"],
                    marker_color=EMOTION_COLORS,
                    text=[f"{v:.1f}" for v in wc_stats["avg_words"]],
                    textposition="outside",
                    customdata=wc_stats["median_words"],
                    hovertemplate=(
                        "<b>%{x}</b><br>Mean words: %{y:.2f}<br>"
                        "Median words: %{customdata:.1f}<extra></extra>"
                    ),
                )
            )
            style_fig(fig_wc, title="Average Words per Sentence by Emotion", height=330)
            fig_wc.update_yaxes(title="Words", range=[0, float(wc_stats["avg_words"].max()) * 1.22])
            st.plotly_chart(fig_wc, width="stretch")

    with c4:
        with st.container(border=True):
            hist_cap = max(20, eda_stats["p99_words"])
            hist_sample = df_clean[df_clean["word_count"] <= hist_cap]
            if len(hist_sample) > 40000:
                hist_sample = hist_sample.sample(40000, random_state=42)
            fig_hist = px.histogram(
                hist_sample,
                x="word_count",
                nbins=32,
                color_discrete_sequence=["#6366F1"],
            )
            style_fig(
                fig_hist,
                title=f"Sentence Length Distribution (≤ {hist_cap} words, 99th pct)",
                height=330,
            )
            fig_hist.update_xaxes(title="Words per Sentence")
            fig_hist.update_yaxes(title="Sentences")
            st.plotly_chart(fig_hist, width="stretch")

    counts_df = pd.DataFrame({
        "emotion": counts_labels,
        "count": counts.values,
        "share_pct": np.round((counts.values / max(1, len(df_clean))) * 100.0, 2),
        "avg_words": np.round(wc_stats["avg_words"].values, 2),
        "median_words": np.round(wc_stats["median_words"].values, 1),
    })
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download counts (CSV)",
            data=counts_df[["emotion", "count"]].to_csv(index=False).encode("utf-8"),
            file_name="emotion_counts.csv",
            mime="text/csv",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download full EDA summary (CSV)",
            data=counts_df.to_csv(index=False).encode("utf-8"),
            file_name="dataset_eda_summary.csv",
            mime="text/csv",
            width="stretch",
        )


# =====================================================================
# PAGE 7: HELP & GUIDE + VIVA CHEAT SHEET
# =====================================================================
else:
    st.subheader("Help, Architecture & Viva Cheat Sheet")

    with st.container(border=True):
        st.markdown("#### Page Guide")
        st.markdown(
            """
            * **Overview:** Live corpus KPIs, emotion color key, and quick-launch buttons.
            * **Live Analyzer:** Single-text inference, sample prompts, confidence gauge, 6-class probabilities, word-weight explainability, similar examples, realtime session timeline, and CSV export (`predictions_history.csv`).
            * **Batch Analyzer:** Multi-line paste or CSV upload (up to 5,000 rows), summary charts, interactive sortable results table, and CSV download (`batch_emotion_predictions.csv`).
            * **Model Lab:** Side-by-side `TF-IDF + SGD` vs. `Hashing + SGD` comparison, confusion matrix, 2D `TruncatedSVD` vs. 2D `LDA` scatter plots, and top predictive keywords.
            * **Emotion Examples:** Browse deduplicated dataset rows per emotion with keyword filtering, shuffling, and CSV export (`examples_<emotion>.csv`).
            * **Dataset Analytics:** Class counts, donut share, mean/median sentence length, word-count histogram, and CSV downloads.
            """
        )

    with st.container(border=True):
        st.markdown("#### Quick Viva Cheat Sheet (AIML Concepts)")
        viva_df = pd.DataFrame([
            ("TF-IDF vs. HashingVectorizer", "TF-IDF maps each word/bigram to a fixed vocabulary column so we can inspect weights. HashingVectorizer hashes text into 65,536 fixed buckets (zero vocabulary RAM) at the cost of slight hash collisions and no direct word names."),
            ("SGDClassifier (loss='log_loss')", "Stochastic Gradient Descent learns linear weights fast on sparse text. Using log_loss gives smooth calibrated probabilities via softmax/logistic loss instead of hard class jumps."),
            ("class_weight='balanced'", "Our dataset has far more 'joy' sentences than 'surprise' sentences. Balanced weights penalize mistakes on rare emotions more heavily, improving Macro F1."),
            ("Matrix-Vector Dot Product (z = w·x + b)", "In the Live Analyzer's 'Why This Emotion?' chart, every active word's TF-IDF score (xᵢ) is multiplied by its learned weight (wᵢ). Positive products push toward the predicted emotion; negative ones push away."),
            ("TruncatedSVD (PCA for Sparse Text)", "Regular PCA centers data (dense matrix = high RAM). TruncatedSVD compresses sparse TF-IDF directly to 2D so we can plot text data while preserving overall variance."),
            ("LDA (Linear Discriminant Analysis)", "Unlike unsupervised SVD/PCA, LDA uses class labels to find axes that push different emotions apart while keeping the same emotion tight together."),
            ("Macro F1 vs. Accuracy", "Accuracy can look high simply by favoring common classes. Macro F1 averages F1 equally across all 6 emotions — a fairer score for imbalanced data."),
        ], columns=["Concept", "20-Second Explanation"])
        st.dataframe(viva_df, hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("#### Technical Details & v2 Fixes")
        st.markdown(
            f"""
            * **Data Source:** `{CSV_PATH}` ({eda_stats['raw_rows']:,} raw rows, {eda_stats['dedup_rows']:,} unique text-label pairs)
            * **Silent Bug Fixed:** In v1, `SGDClassifier(loss="log", class_weight="balanced")` with `partial_fit()` raised an exception on scikit-learn >= 1.3 and silently fell back to LogisticRegression. v2 uses `loss="log_loss"` with `.fit()` cleanly.
            * **Performance:** Similarity lookup uses a cached, deduplicated per-emotion index instead of re-vectorizing up to 141k rows per click.
            * **Author:** {AUTHOR_TEXT} — [github.com/BlacklegCODE]({AUTHOR_LINK})
            """
        )

# Clean inline footer (no overlapping fixed position box)
st.markdown(
    f'<div class="app-footer">{esc(AUTHOR_TEXT)} · <a href="{AUTHOR_LINK}" target="_blank">GitHub</a> · Built with Streamlit, scikit-learn &amp; Plotly</div>',
    unsafe_allow_html=True,
)
