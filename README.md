# 🛍️ Fashion Context Retrieval — Multimodal Semantic Image Search with CLIP + FAISS

> Describe what someone is wearing AND where they are → retrieve visually matching fashion images using compositional attribute-grounded understanding, not just keyword tags.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![FashionCLIP](https://img.shields.io/badge/FashionCLIP-Embeddings-E91E63?style=flat-square)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-00A67E?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-Pose_Scoring-5C3EE8?style=flat-square)

---

## 🎯 Overview

Built as the **Glance ML Internship Assignment**, this project implements **Compositional Attribute-Grounded Retrieval (CAGR)** — a multimodal fashion search system that correctly binds color to garment type ("red *tie* and white *shirt*", not just "red" + "white") and understands environmental context ("formal office", "street", "park").

---

## ✨ Features

- 🎨 **Compositional Queries** — correctly binds attributes to objects (color → garment type)
- 🌍 **Context-Aware** — understands setting/scene alongside outfit
- 👤 **Pose-Based Region Scoring** — weights garment regions by body pose for precision
- ⚡ **FAISS ANN Search** — fast approximate nearest-neighbour over large image databases
- 🔗 **FashionCLIP Embeddings** — domain-specific visual-language model for fashion

---

## 🏗️ Architecture

```
Query: "A red tie and a white shirt in a formal setting"
  ↓
  ├─ Global embedding (FashionCLIP) → FAISS similarity search
  ├─ Attribute binding (red→tie, white→shirt) → region-level scoring
  └─ Context embedding (formal office) → scene re-ranking
  ↓
Top-K ranked fashion images
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Vision-Language Model | FashionCLIP |
| Vector Search | FAISS |
| Pose Estimation | OpenCV / MediaPipe |
| Language | Python 3.10+ |
| Notebook | Jupyter |

---

## 🚀 Quick Start

```bash
git clone https://github.com/devcode-X/fashion-context-retrieval
cd fashion-context-retrieval
pip install -r requirements.txt

# Run the notebook
jupyter notebook fashion_retrieval.ipynb
```
