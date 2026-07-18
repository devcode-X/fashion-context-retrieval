"""
retriever.py — Part B: Query Parsing & Compositional Retrieval.

Accepts a natural language query and returns the top-k matching images
using a two-stage scoring pipeline:
  1. FAISS candidate shortlist (global cosine similarity).
  2. Region-grounded re-scoring (parsed colour-garment pairs matched
     against the correct body-region crop embeddings).

Run standalone:  python retriever.py "A red tie and a white shirt"
"""

import os
import pickle
import sys

import faiss
import numpy as np
import spacy

from config import (
    COLORS,
    GARMENT_REGION,
    INDEX_DIR,
    EVAL_QUERIES,
)
from model import load_model, embed_text


def load_index(index_dir=INDEX_DIR):
    """Load saved records and FAISS index from disk."""
    records_path = os.path.join(index_dir, "records.pkl")
    index_path = os.path.join(index_dir, "global.index")

    with open(records_path, "rb") as f:
        records = pickle.load(f)
    index = faiss.read_index(index_path)

    print(f"Loaded {len(records)} records from {records_path}")
    return records, index


def load_spacy():
    """Load the spaCy English model for query parsing."""
    return spacy.load("en_core_web_sm")


def parse_query(query, nlp):
    """Extract (colour, garment, region) pairs from a natural-language query.

    Example:
      'a red tie and a white shirt'
      → [{'color': 'red',  'garment': 'tie',   'region': 'upper'},
         {'color': 'white', 'garment': 'shirt', 'region': 'upper'}]
    """
    tokens = [t.text for t in nlp(query.lower())]
    pairs = []
    for i, t in enumerate(tokens):
        if t in GARMENT_REGION:
            color = next(
                (tokens[j] for j in range(max(0, i - 3), i) if tokens[j] in COLORS),
                None,
            )
            pairs.append(
                {"garment": t, "color": color, "region": GARMENT_REGION[t]}
            )
    return pairs


def retrieve(
    query,
    records,
    index,
    model,
    processor,
    nlp,
    k=5,
    candidate_pool=30,
    w_global=0.5,
    w_region=0.5,
):
    """Run compositional retrieval: global FAISS shortlist + region re-scoring.

    Parameters
    ----------
    query : str
        Natural-language search query.
    records : list[dict]
        Pre-indexed image records (from indexer.py).
    index : faiss.Index
        FAISS index over global embeddings.
    model, processor : FashionCLIP model & processor.
    nlp : spaCy Language model.
    k : int
        Number of results to return.
    candidate_pool : int
        How many FAISS candidates to re-score.
    w_global, w_region : float
        Fusion weights for global vs. region-grounded scores.

    Returns
    -------
    list of (score, record) tuples, sorted by descending score.
    """
    pairs = parse_query(query, nlp)
    q_vec = embed_text(query, model, processor).astype("float32")

    # Stage 1 — FAISS shortlist
    D, I = index.search(q_vec[None, :], candidate_pool)

    # Stage 2 — region-grounded re-scoring
    scored = []
    for idx in I[0]:
        rec = records[idx]

        region_score, n = 0.0, 0
        for p in pairs:
            phrase = (
                f"{p['color']} {p['garment']}" if p["color"] else p["garment"]
            )
            p_vec = embed_text(phrase, model, processor)
            crop_vec = rec.get(p["region"])  # upper/lower crop embedding
            target = crop_vec if crop_vec is not None else rec["global"]
            region_score += float(p_vec @ target)
            n += 1

        region_score = (
            region_score / n if n else float(q_vec @ rec["global"])
        )
        final = w_global * float(q_vec @ rec["global"]) + w_region * region_score
        scored.append((final, rec))

    scored.sort(key=lambda x: -x[0])
    return scored[:k]


# ─── CLI test mode ───────────────────────────────────────────────────────────
def main():
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None

    model, processor = load_model()
    records, index = load_index()
    nlp = load_spacy()

    queries = [query] if query else EVAL_QUERIES
    for q in queries:
        print(f"\n{'='*60}")
        print(f"Query: {q}")
        print(f"Parsed: {parse_query(q, nlp)}")
        results = retrieve(q, records, index, model, processor, nlp, k=5)
        for rank, (score, rec) in enumerate(results, 1):
            print(
                f"  {rank}. score={score:.4f}  color={rec['color']}  "
                f"env={rec['env']}  {os.path.basename(rec['path'])}"
            )


if __name__ == "__main__":
    main()
