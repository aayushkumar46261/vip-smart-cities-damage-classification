"""Shared configuration for the VIP Smart Cities building damage classification project."""

from pathlib import Path

# Project paths
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

# Competition dataset defaults
DATASET_ZIP_NAME = "vip-smart-cities-fall-2026-final-project.zip"
EXPECTED_TEST_IMAGES = 498
VALIDATION_FRACTION = 0.20

# Class definitions (numeric labels match competition instructions exactly)
CLASS_NAMES = ["HvD", "MiD", "MoD", "UD"]
CLASS_DESCRIPTIONS = {
    "HvD": "Heavy Damage",
    "MiD": "Minor Damage",
    "MoD": "Moderate Damage",
    "UD": "Undamaged",
}
LABEL_MAPPING = {name: idx for idx, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# Image & training defaults
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
CONVNEXT_SEED = 123
NUM_CV_FOLDS = 5

# Pretrained vision backbone for frozen feature extraction
DINOV2_MODEL_ID = "facebook/dinov2-base"
DINOV2_BATCH_SIZE = 16
