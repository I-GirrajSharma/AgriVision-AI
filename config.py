"""
Central configuration for AgriVision AI.

Every path in the project is derived from PROJECT_ROOT, so the project works
from any folder on any machine (no hardcoded C:\\Users\\... paths).

Values that differ between machines (e.g. where the dataset lives) can be
overridden with environment variables instead of editing this file.
"""

from __future__ import annotations

import os
from pathlib import Path

# Hide TensorFlow's informational start-up messages (oneDNN, CPU instructions).
# Warnings and errors are still shown. Must be set before TensorFlow is imported;
# every script imports config first.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# ---------------------------------------------------------------------------
# Project identity
# ---------------------------------------------------------------------------
APP_NAME = "AgriVision AI"
APP_TAGLINE = "Smarter Crop Health. Better Agricultural Decisions."
APP_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Core directories
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = Path(
    os.environ.get("AGRIVISION_DATASET_DIR", DATASET_DIR / "raw")
).resolve()
PROCESSED_DATA_DIR = DATASET_DIR / "processed"

MODEL_DIR = PROJECT_ROOT / "model"
SAVED_MODELS_DIR = MODEL_DIR / "saved_models"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
DISEASE_INFO_DIR = PROJECT_ROOT / "disease_info"
ASSETS_DIR = PROJECT_ROOT / "assets"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
DOCS_DIR = PROJECT_ROOT / "docs"

# ---------------------------------------------------------------------------
# Data files produced by the pipeline
# ---------------------------------------------------------------------------
DATASET_INFO_FILE = DATASET_DIR / "dataset_info.json"
DATASET_CHARTS_DIR = EVALUATION_DIR / "dataset"          # analysis charts
SPLIT_FILES = {
    "train": PROCESSED_DATA_DIR / "train.csv",
    "val": PROCESSED_DATA_DIR / "val.csv",
    "test": PROCESSED_DATA_DIR / "test.csv",
}
CORRUPT_IMAGES_FILE = PROCESSED_DATA_DIR / "corrupted_images.csv"

CLASS_NAMES_FILE = MODEL_DIR / "class_names.json"
BEST_MODEL_FILE = MODEL_DIR / "trained_model.keras"      # model used by the app
BEST_MODEL_INFO_FILE = MODEL_DIR / "best_model.json"     # which model won and why

# Per-model artefacts: model name -> saved .keras file
MODEL_NAMES = ("custom_cnn", "mobilenetv2")
MODEL_FILES = {name: SAVED_MODELS_DIR / f"{name}.keras" for name in MODEL_NAMES}

DISEASE_INFO_FILE = DISEASE_INFO_DIR / "diseases.json"
STYLES_FILE = ASSETS_DIR / "styles.css"
LOGO_FILE = ASSETS_DIR / "logo.svg"

DATABASE_FILE = Path(
    os.environ.get("AGRIVISION_DB_PATH", PROJECT_ROOT / "prediction_history.db")
).resolve()


def model_eval_dir(model_name: str) -> Path:
    """Folder holding graphs/metrics for one model, e.g. evaluation/mobilenetv2/."""
    return EVALUATION_DIR / model_name


MODEL_COMPARISON_FILE = EVALUATION_DIR / "model_comparison.json"

# ---------------------------------------------------------------------------
# Image & training settings
# ---------------------------------------------------------------------------
IMG_SIZE = 224                       # MobileNetV2's native input size
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
BATCH_SIZE = int(os.environ.get("AGRIVISION_BATCH_SIZE", 32))
RANDOM_SEED = 42                     # makes the split & training reproducible

# Train / validation / test split (must sum to 1.0)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Epoch limits (EarlyStopping usually stops earlier)
# Run 1 used CNN 25 / head 10 / fine-tune 10 epochs; MobileNetV2 was still
# improving when fine-tuning ended, so run 2 allows more (EarlyStopping decides).
CNN_EPOCHS = int(os.environ.get("AGRIVISION_CNN_EPOCHS", 30))
MOBILENET_HEAD_EPOCHS = int(os.environ.get("AGRIVISION_HEAD_EPOCHS", 8))
MOBILENET_FINETUNE_EPOCHS = int(os.environ.get("AGRIVISION_FINETUNE_EPOCHS", 20))

# Class weighting: "sqrt_balanced" softens "balanced" weights with a square root.
# Run 1 used plain "balanced" (Potato healthy weight 9.1) and the models
# over-predicted that class (precision 0.71 / 0.56).
CLASS_WEIGHT_METHOD = "sqrt_balanced"     # "balanced" | "sqrt_balanced" | "none"
EARLY_STOPPING_PATIENCE = 5

# Optional: limit images per class for a quick CPU smoke-test (0 = use all)
MAX_IMAGES_PER_CLASS = int(os.environ.get("AGRIVISION_MAX_PER_CLASS", 0))

# ---------------------------------------------------------------------------
# Upload & prediction settings
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_PIL_FORMATS = ("JPEG", "PNG", "WEBP")   # checked from file content, not just the name
# TensorFlow's decoder reads only these; others (WebP) are converted to PNG first.
TF_DECODABLE_FORMATS = ("JPEG", "PNG")
MAX_UPLOAD_SIZE_MB = 10
MIN_IMAGE_DIMENSION = 64                # reject tiny images (px)

# Softmax confidence is NOT a probability of being correct.
# Below these thresholds the app shows warnings instead of a firm answer.
LOW_CONFIDENCE_THRESHOLD = 0.70         # amber warning
REJECT_CONFIDENCE_THRESHOLD = 0.40      # "unable to identify" — no forced prediction
TOP_K_PREDICTIONS = 3

# "Does this look like a leaf at all?" pre-check (utils/image_utils.leaf_colour_fraction).
# Share of pixels with leaf colours (green / yellow / brown, not grey, not too dark).
# Calibrated on all 17,530 train + validation images: lowest value 0.037, so
# 0.03 rejects none of them, while a plain blue or grey image scores ~0.
LEAF_COLOUR_MIN_FRACTION = 0.03

# ---------------------------------------------------------------------------
# UI colour palette (shared by CSS and Plotly charts)
# ---------------------------------------------------------------------------
COLORS = {
    "forest": "#163A2B",
    "primary": "#287A52",
    "light_green": "#E8F2EB",
    "background": "#F7F8F5",
    "text": "#202923",
    "muted": "#768078",
    "card": "#FFFFFF",
    "border": "#E3E7E1",
    "danger": "#B5533C",      # muted red-orange for diseased
    "warning": "#C98A1B",     # amber for low confidence
}

# Chart marks: validated for colour-blind separation against a white surface.
# Always paired with a legend / text label, never colour alone.
CHART_COLORS = {
    "healthy": "#287A52",
    "diseased": "#D9774A",
    "neutral": "#9AA39C",
    "grid": "#E3E7E1",
    # Two-series charts (train vs validation, CNN vs MobileNetV2)
    "series_a": "#287A52",
    "series_b": "#4A72C4",
}

# Human-readable model names
MODEL_DISPLAY_NAMES = {"custom_cnn": "Custom CNN", "mobilenetv2": "MobileNetV2"}

# Learning rates
CNN_LEARNING_RATE = 1e-3
MOBILENET_HEAD_LR = 1e-3
MOBILENET_FINETUNE_LR = 1e-4   # run 1 used 1e-5: too slow; 1e-4 = TF tutorial setting
MOBILENET_FINETUNE_FROM_LAYER = 100   # unfreeze MobileNetV2 layers from this index on

# Quick-test mode outputs (never used by the app)
QUICK_RUN_DIR = SAVED_MODELS_DIR / "quick"

# Files inside the dataset folder that are not training images.
DATASET_MANIFEST_FILE = PROCESSED_DATA_DIR / "image_manifest.csv"
DUPLICATES_FILE = PROCESSED_DATA_DIR / "duplicate_images.csv"


def validate_split_ratios() -> None:
    """Fail early if someone edits the split ratios incorrectly."""
    total = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.3f}")


def ensure_directories() -> None:
    """Create all runtime/output folders if they don't exist yet."""
    for folder in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAVED_MODELS_DIR,
        EVALUATION_DIR,
        DATASET_CHARTS_DIR,
        UPLOADS_DIR,
        DATABASE_FILE.parent,
        *(model_eval_dir(name) for name in MODEL_NAMES),
    ):
        folder.mkdir(parents=True, exist_ok=True)


validate_split_ratios()
