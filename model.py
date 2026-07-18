"""
model.py — FashionCLIP model loading and embedding utilities.

Provides functions to:
  • Load the FashionCLIP model and processor (cached).
  • Embed images and text into normalised feature vectors.
  • Pre-compute vocabulary embeddings for zero-shot tagging.
  • Tag an image vector against a vocabulary (e.g. dominant colour).
"""

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from config import DEVICE, MODEL_NAME


def load_model():
    """Load FashionCLIP model + processor and move to the configured device."""
    print(f"Loading {MODEL_NAME} on {DEVICE} ...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    print("Model loaded.")
    return model, processor


@torch.no_grad()
def embed_image(pil_img, model, processor):
    """Return an L2-normalised image embedding (numpy, float32)."""
    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)
    feat = model.get_image_features(**inputs)
    return (feat / feat.norm(dim=-1, keepdim=True)).cpu().numpy()[0]


@torch.no_grad()
def embed_text(text, model, processor):
    """Return an L2-normalised text embedding (numpy, float32)."""
    inputs = processor(
        text=[text], return_tensors="pt", padding=True, truncation=True
    ).to(DEVICE)
    feat = model.get_text_features(**inputs)
    return (feat / feat.norm(dim=-1, keepdim=True)).cpu().numpy()[0]


def precompute_vocab_embeddings(vocab, model, processor, template="a photo of {}"):
    """Embed every item in *vocab* using the given template string."""
    return np.stack([embed_text(template.format(v), model, processor) for v in vocab])


def tag_from_vecs(img_vec, vecs, vocab):
    """Return the best-matching vocabulary label and its cosine similarity."""
    sims = img_vec @ vecs.T
    i = int(np.argmax(sims))
    return vocab[i], float(sims[i])
