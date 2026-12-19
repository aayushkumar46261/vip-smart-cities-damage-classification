"""Dataset extraction, stratified splitting, tf.data pipelines, and submission checks."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from configs.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EXPECTED_TEST_IMAGES,
    IMAGE_SIZE,
    LABEL_MAPPING,
    NUM_CLASSES,
    RANDOM_SEED,
    VALIDATION_FRACTION,
)


def extract_dataset_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract the competition ZIP archive and return the folder containing sample_submission.csv."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extract_dir)
    return next(extract_dir.rglob("sample_submission.csv")).parent


def build_stratified_split(
    train_folder: Path,
    val_fraction: float = VALIDATION_FRACTION,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible stratified train/validation split from PNG filenames."""
    image_paths = sorted(train_folder.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No PNG training images found in {train_folder}")

    image_labels = [LABEL_MAPPING[path.stem.rsplit("_", 1)[1]] for path in image_paths]
    table = pd.DataFrame({"path": [str(p) for p in image_paths], "label": image_labels})

    train_rows, val_rows = train_test_split(
        table,
        test_size=val_fraction,
        random_state=seed,
        stratify=table["label"],
    )
    return train_rows.reset_index(drop=True), val_rows.reset_index(drop=True)


def compute_class_weights(train_rows: pd.DataFrame, num_classes: int = NUM_CLASSES) -> dict[int, float]:
    """Compute balanced inverse-frequency class weights from the training split."""
    counts = train_rows["label"].value_counts().sort_index()
    total = len(train_rows)
    return {int(label): float(total / (num_classes * count)) for label, count in counts.items()}


def verify_no_exact_duplicates(train_rows: pd.DataFrame, val_rows: pd.DataFrame) -> None:
    """Assert that no exact duplicate image files appear across train/validation splits."""
    all_paths = list(train_rows["path"]) + list(val_rows["path"])
    hashes = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in all_paths]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate image files detected; group duplicates before cross-validation.")


def load_image(image_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Decode a PNG image to 3 RGB channels and resize to IMAGE_SIZE (pixel range 0-255)."""
    image = tf.io.decode_png(tf.io.read_file(image_path), channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label


def make_tf_dataset(
    rows: pd.DataFrame,
    training: bool = False,
    batch_size: int = BATCH_SIZE,
    cache: bool = False,
    seed: int = RANDOM_SEED,
) -> tf.data.Dataset:
    """Build a batched, prefetched tf.data.Dataset from a DataFrame with 'path' and 'label' columns."""
    dataset = tf.data.Dataset.from_tensor_slices((rows["path"].values, rows["label"].values))
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        dataset = dataset.cache()
    if training:
        dataset = dataset.shuffle(len(rows), seed=seed)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_test_dataframe(data_folder: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sample_submission, test_rows) matching sample_submission.csv ID order exactly."""
    sample_submission = pd.read_csv(data_folder / "sample_submission.csv")
    test_folder = data_folder / "test"
    test_paths = [str(test_folder / image_id) for image_id in sample_submission["ID"]]
    if not all(Path(p).is_file() for p in test_paths):
        raise FileNotFoundError("One or more test images listed in sample_submission.csv are missing.")
    test_rows = pd.DataFrame({"path": test_paths, "label": np.zeros(len(test_paths), dtype=int)})
    return sample_submission, test_rows


def validate_and_save_submission(
    sample_submission: pd.DataFrame,
    predictions: np.ndarray,
    test_folder: Path,
    output_path: Path,
    expected_count: int = EXPECTED_TEST_IMAGES,
) -> pd.DataFrame:
    """Verify submission integrity against sample_submission.csv and save to CSV."""
    submission = sample_submission.copy()
    submission["Label"] = np.asarray(predictions, dtype=int)

    assert list(submission.columns) == ["ID", "Label"], "Unexpected submission columns."
    assert len(submission) == expected_count, f"Expected {expected_count} rows, got {len(submission)}."
    assert submission["ID"].is_unique, "Duplicate IDs found in submission."
    assert submission["ID"].equals(sample_submission["ID"]), "ID order does not match sample_submission.csv."
    assert set(submission["ID"]) == {p.name for p in test_folder.glob("*.png")}, "Test filename mismatch."
    assert submission["Label"].isin(range(len(CLASS_NAMES))).all(), "Predictions must be integers in [0, 3]."
    assert not submission.isna().any().any(), "Submission contains NaN values."

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
