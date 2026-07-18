"""
config.py — Central configuration for the Fashion Context Retrieval system.

All constants, paths, vocabularies, and device settings are defined here
so that every other module imports from a single source of truth.
"""

import os
import torch

# ─── Device ──────────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ─── Model ───────────────────────────────────────────────────────────────────
MODEL_NAME = "patrickjohncyh/fashion-clip"  # CLIP fine-tuned on fashion data

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "..", "val_test2020", "test")
INDEX_DIR = os.path.join(BASE_DIR, "index_data")
POSE_MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker.task")

os.makedirs(INDEX_DIR, exist_ok=True)

# ─── Attribute Vocabularies ──────────────────────────────────────────────────
COLORS = [
    "red", "blue", "green", "yellow", "black", "white",
    "grey", "brown", "pink", "purple", "orange", "beige", "navy",
]

UPPER_GARMENTS = [
    "shirt", "blazer", "jacket", "hoodie", "t-shirt",
    "sweater", "coat", "tie", "blouse", "raincoat",
]

LOWER_GARMENTS = ["pants", "trousers", "jeans", "skirt", "shorts"]

FULL_GARMENTS = ["dress", "suit", "gown"]

ENVIRONMENTS = [
    "office interior", "urban street", "park",
    "home interior", "city street",
]

# ─── Region Mapping ─────────────────────────────────────────────────────────
GARMENT_REGION = {g: "upper" for g in UPPER_GARMENTS}
GARMENT_REGION.update({g: "lower" for g in LOWER_GARMENTS})
GARMENT_REGION.update({g: "full" for g in FULL_GARMENTS})

# ─── Evaluation Queries ─────────────────────────────────────────────────────
EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]
