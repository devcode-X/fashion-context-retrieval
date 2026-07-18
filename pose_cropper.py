"""
pose_cropper.py — Pose-based region cropping using MediaPipe.

Splits a person image into upper-body and lower-body crops using
shoulder / hip / ankle landmarks.  Falls back gracefully to (None, None)
when no person is detected (e.g. flat-lay product shots).
"""

import os
import urllib.request

import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from config import POSE_MODEL_PATH

# URL for the MediaPipe pose-landmarker lite model
_POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def _ensure_pose_model():
    """Download the MediaPipe pose-landmarker model if it doesn't exist locally."""
    if not os.path.exists(POSE_MODEL_PATH):
        print(f"Downloading pose landmarker model to {POSE_MODEL_PATH} ...")
        urllib.request.urlretrieve(_POSE_MODEL_URL, POSE_MODEL_PATH)
        print("Done.")


def init_pose_landmarker():
    """Initialise and return a MediaPipe PoseLandmarker instance."""
    _ensure_pose_model()
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
    )
    return PoseLandmarker.create_from_options(options)


def get_upper_lower_crops(pil_img, landmarker):
    """Split a person image into upper-body / lower-body crops.

    Uses shoulder, hip, and ankle pose landmarks to determine the split.
    Returns (upper_crop, lower_crop) as PIL Images, or (None, None) if
    no person is detected — the caller should fall back to the global
    embedding in that case.
    """
    img_np = np.array(pil_img.convert("RGB"))
    h, w = img_np.shape[:2]

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_np)
    result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        return None, None

    lm = result.pose_landmarks[0]

    shoulder_y = int(((lm[11].y + lm[12].y) / 2) * h)
    hip_y = int(((lm[23].y + lm[24].y) / 2) * h)
    ankle_y = int(((lm[27].y + lm[28].y) / 2) * h)

    # Ensure ordering
    shoulder_y, hip_y, ankle_y = sorted(
        [max(0, shoulder_y), min(h, hip_y), min(h, ankle_y)]
    )

    upper = (
        pil_img.crop((0, max(0, shoulder_y - 10), w, hip_y))
        if hip_y > shoulder_y
        else None
    )
    lower = (
        pil_img.crop((0, hip_y, w, min(h, ankle_y + 10)))
        if ankle_y > hip_y
        else None
    )

    return upper, lower
