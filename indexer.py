"""
indexer.py — Part A: Feature Extraction & Vector Storage.

Processes every image in IMAGE_DIR:
  1. Computes a global FashionCLIP embedding.
  2. Runs pose-based region cropping → upper-body & lower-body embeddings.
  3. Tags dominant colour and environment zero-shot.
  4. Builds a FAISS IndexFlatIP (cosine similarity on L2-normed vectors).
  5. Saves records.pkl + global.index to INDEX_DIR.

Run:  python indexer.py
"""

import glob
import os
import pickle
import sys

import faiss
import numpy as np
from PIL import Image
from tqdm import tqdm

from config import (
    COLORS,
    ENVIRONMENTS,
    IMAGE_DIR,
    INDEX_DIR,
)
from model import (
    load_model,
    embed_image,
    precompute_vocab_embeddings,
    tag_from_vecs,
)
from pose_cropper import init_pose_landmarker, get_upper_lower_crops


def discover_images(image_dir):
    """Recursively find all jpg/png/jpeg images under *image_dir*."""
    paths = sorted(
        glob.glob(os.path.join(image_dir, "**", "*.jpg"), recursive=True)
        + glob.glob(os.path.join(image_dir, "**", "*.png"), recursive=True)
        + glob.glob(os.path.join(image_dir, "**", "*.jpeg"), recursive=True)
    )
    return paths


def build_index(image_paths, model, processor, landmarker, color_vecs, env_vecs):
    """Index every image and return a list of record dicts."""
    records = []
    for path in tqdm(image_paths, desc="Indexing images"):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue

        # Global embedding
        g_vec = embed_image(img, model, processor)

        # Pose-based region crops
        u_crop, l_crop = get_upper_lower_crops(img, landmarker)
        u_vec = embed_image(u_crop, model, processor) if u_crop is not None else None
        l_vec = embed_image(l_crop, model, processor) if l_crop is not None else None

        # Zero-shot tagging
        color, _ = tag_from_vecs(g_vec, color_vecs, COLORS)
        env, _ = tag_from_vecs(g_vec, env_vecs, ENVIRONMENTS)

        records.append(
            {
                "path": path,
                "global": g_vec,
                "upper": u_vec,
                "lower": l_vec,
                "color": color,
                "env": env,
            }
        )

    return records


def save_index(records, index_dir):
    """Persist records and FAISS index to disk."""
    global_mat = np.stack([r["global"] for r in records]).astype("float32")
    index_global = faiss.IndexFlatIP(global_mat.shape[1])
    index_global.add(global_mat)

    records_path = os.path.join(index_dir, "records.pkl")
    index_path = os.path.join(index_dir, "global.index")

    with open(records_path, "wb") as f:
        pickle.dump(records, f)
    faiss.write_index(index_global, index_path)

    print(f"Saved {len(records)} records  ->  {records_path}")
    print(f"Saved FAISS index            ->  {index_path}")


def main():
    # Discover images
    image_paths = discover_images(IMAGE_DIR)
    print(f"Found {len(image_paths)} images in {IMAGE_DIR}")

    if not image_paths:
        print("ERROR: No images found. Check IMAGE_DIR in config.py.")
        sys.exit(1)

    # Load model & pose landmarker
    model, processor = load_model()
    landmarker = init_pose_landmarker()

    # Pre-compute vocabulary embeddings
    print("Pre-computing vocabulary embeddings ...")
    color_vecs = precompute_vocab_embeddings(COLORS, model, processor)
    env_vecs = precompute_vocab_embeddings(
        ENVIRONMENTS, model, processor, template="a photo taken in a {}"
    )

    # Build the index
    records = build_index(
        image_paths, model, processor, landmarker, color_vecs, env_vecs
    )
    print(f"Indexed {len(records)} images")

    # Save
    save_index(records, INDEX_DIR)
    print("Indexing complete!")


if __name__ == "__main__":
    main()
