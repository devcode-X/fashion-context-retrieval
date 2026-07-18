"""
app.py — Streamlit UI for Fashion & Context Retrieval.

Provides an interactive web interface to search the indexed fashion
image database using natural-language queries.  Uses the same
compositional retrieval logic as retriever.py.

Run:  streamlit run app.py
"""

import os
import streamlit as st
from PIL import Image

from config import EVAL_QUERIES
from model import load_model, embed_text
from retriever import load_index, load_spacy, parse_query

from config import COLORS, GARMENT_REGION

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fashion & Context Retrieval",
    page_icon="👗",
    layout="wide",
)

# ─── Custom CSS for premium look ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main { background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%); }

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    h1 {
        background: linear-gradient(90deg, #e879f9, #818cf8, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
        font-size: 2.5rem !important;
    }

    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 12px;
        color: white;
        padding: 12px 16px;
        font-size: 1rem;
    }
    .stTextInput > div > div > input:focus {
        border-color: #818cf8;
        box-shadow: 0 0 20px rgba(129,140,248,0.25);
    }

    .stButton > button {
        background: linear-gradient(135deg, #818cf8, #e879f9);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 10px 32px;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(129,140,248,0.4);
    }

    .result-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 12px;
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
    }
    .result-card:hover {
        border-color: rgba(129,140,248,0.4);
        box-shadow: 0 8px 32px rgba(129,140,248,0.15);
        transform: translateY(-4px);
    }

    .score-badge {
        background: linear-gradient(135deg, #818cf8, #e879f9);
        color: white;
        border-radius: 8px;
        padding: 4px 12px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }

    .tag {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        color: #a5b4fc;
        display: inline-block;
        margin: 2px;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .parsed-info {
        background: rgba(129,140,248,0.1);
        border: 1px solid rgba(129,140,248,0.2);
        border-radius: 10px;
        padding: 10px 16px;
        margin: 10px 0;
        color: #c7d2fe;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Cached resource loading ────────────────────────────────────────────────
@st.cache_resource
def load_all():
    """Load model, index, and NLP — cached across Streamlit reruns."""
    model, processor = load_model()
    records, index = load_index()
    nlp = load_spacy()
    return model, processor, records, index, nlp


model, processor, records, index, nlp = load_all()


# ─── Retrieval function (inlined to use cached resources) ────────────────────
def do_retrieve(query, k=5, pool=30, w_global=0.5, w_region=0.5):
    """Run compositional retrieval against the loaded index."""
    import numpy as np

    pairs = parse_query(query, nlp)
    q_vec = embed_text(query, model, processor).astype("float32")

    D, I = index.search(q_vec[None, :], pool)

    scored = []
    for idx in I[0]:
        rec = records[idx]
        region_score, n = 0.0, 0
        for p in pairs:
            phrase = (
                f"{p['color']} {p['garment']}" if p["color"] else p["garment"]
            )
            p_vec = embed_text(phrase, model, processor)
            crop_vec = rec.get(p["region"])
            target = crop_vec if crop_vec is not None else rec["global"]
            region_score += float(p_vec @ target)
            n += 1

        region_score = (
            region_score / n if n else float(q_vec @ rec["global"])
        )
        final = w_global * float(q_vec @ rec["global"]) + w_region * region_score
        scored.append((final, rec))

    scored.sort(key=lambda x: -x[0])
    return scored[:k], pairs


# ─── UI Layout ───────────────────────────────────────────────────────────────
st.markdown("# 👗 Fashion & Context Retrieval")
st.markdown(
    '<p class="subtitle">Compositional Attribute-Grounded Retrieval — '
    "FashionCLIP + pose-based region scoring</p>",
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    k = st.slider("Number of results", 1, 10, 5)
    w_global = st.slider("Global weight", 0.0, 1.0, 0.5, 0.05)
    w_region = st.slider("Region weight", 0.0, 1.0, 0.5, 0.05)

    st.markdown("---")
    st.markdown("### 📋 Example Queries")
    for eq in EVAL_QUERIES:
        if st.button(eq, key=eq):
            st.session_state["query"] = eq

    st.markdown("---")
    st.markdown(
        "### 📊 Index Stats\n"
        f"- **Images indexed**: {len(records)}\n"
        f"- **Embedding dim**: {records[0]['global'].shape[0] if records else 'N/A'}\n"
    )

# Main search bar
default_query = st.session_state.get("query", EVAL_QUERIES[0])
query = st.text_input(
    "🔍 Describe what you're looking for",
    value=default_query,
    key="search_input",
)

if st.button("🚀 Search", use_container_width=True):
    with st.spinner("Searching..."):
        results, pairs = do_retrieve(
            query, k=k, w_global=w_global, w_region=w_region
        )

    # Show parsed query info
    if pairs:
        parts = []
        for p in pairs:
            label = f"{p['color']} {p['garment']}" if p["color"] else p["garment"]
            parts.append(f"**{label}** → _{p['region']}_ region")
        st.markdown(
            f'<div class="parsed-info">🧩 Parsed: {" &nbsp;|&nbsp; ".join(parts)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="parsed-info">🧩 No specific garments parsed — '
            "using global semantic matching</div>",
            unsafe_allow_html=True,
        )

    # Display results
    cols = st.columns(min(k, len(results)))
    for col, (score, rec) in zip(cols, results):
        with col:
            # Check if image path exists
            img_path = rec["path"]
            if os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB")
                st.image(img, use_container_width=True)
            else:
                st.warning(f"Image not found:\n{os.path.basename(img_path)}")

            st.markdown(
                f'<div style="text-align:center">'
                f'<span class="score-badge">{score:.3f}</span><br>'
                f'<span class="tag">🎨 {rec["color"]}</span> '
                f'<span class="tag">📍 {rec["env"]}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

st.markdown("---")
st.caption(
    "Built with FashionCLIP · MediaPipe Pose · FAISS · Streamlit | "
    "Glance ML Internship Assignment"
)
