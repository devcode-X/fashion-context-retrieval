# Multimodal Fashion & Context Retrieval

**Glance ML Internship Assignment**

Compositional Attribute-Grounded Retrieval (CAGR) — FashionCLIP + Pose-Based Region Scoring + FAISS

---

## Overview

This project builds an intelligent fashion image search engine that understands:
- **What** someone is wearing (garment type, colour)
- **Where** they are (office, park, street)
- **Compositional queries** like "red tie and white shirt" (binds colour to garment correctly)

## Architecture

```
Query: "A red tie and a white shirt in a formal setting"
  │
  ├─ Global embedding (FashionCLIP) ─→ FAISS shortlist (top 30)
  │
  ├─ spaCy parse → [(red, tie, upper), (white, shirt, upper)]
  │
  └─ Region re-scoring:
       ├─ "red tie"    ↔ upper-body crop embedding
       └─ "white shirt" ↔ upper-body crop embedding
       │
       final_score = 0.5 × global_sim + 0.5 × avg_region_sim
```

## Setup

### 1. Create & activate virtual environment
```bash
cd fashion_retrieval
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Build the index (Part A)
```bash
python indexer.py
```
This processes all images, computes embeddings, and saves the FAISS index.

### 4. Test retrieval (Part B — CLI)
```bash
python retriever.py "A person in a bright yellow raincoat"
```

### 5. Run the Streamlit app
```bash
streamlit run app.py
```

### 6. Generate the PDF report
```bash
python generate_pdf.py
```

## Project Structure

| File | Purpose |
|---|---|
| `config.py` | Central configuration — paths, vocabularies, device |
| `model.py` | FashionCLIP model loading & embedding functions |
| `pose_cropper.py` | MediaPipe pose-based upper/lower body cropping |
| `indexer.py` | **Part A**: Image indexing pipeline |
| `retriever.py` | **Part B**: Query parsing & compositional retrieval |
| `app.py` | Streamlit interactive demo |
| `generate_pdf.py` | Assignment PDF report generator |

## Evaluation Queries

1. "A person in a bright yellow raincoat."
2. "Professional business attire inside a modern office."
3. "Someone wearing a blue shirt sitting on a park bench."
4. "Casual weekend outfit for a city walk."
5. "A red tie and a white shirt in a formal setting."
