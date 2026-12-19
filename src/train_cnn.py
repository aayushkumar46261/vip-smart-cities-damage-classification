"""CNN transfer learning pipelines: MobileNetV2, EfficientNetB0, and ConvNeXt-Tiny.

All models consume RGB images in the 0-255 pixel range and share the same
stratified 80/20 split (3,310 train / 828 validation images).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from configs.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CONVNEXT_SEED,
    DATA_DIR,
    IMAGE_SIZE,
    NUM_CLASSES,
    RANDOM_SEED,
)
from src.data import (
    build_stratified_split,
    build_test_dataframe,
    compute_class_weights,
    make_tf_dataset,
)


def _freeze_batch_norm(backbone: tf.keras.Model) -> None:
    """Keep BatchNormalization layers frozen during fine-tuning."""
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False


def flipped_dataset(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Horizontally flip every image batch for 2-view test-time augmentation (TTA)."""
    return dataset.map(lambda images, labels: (tf.image.flip_left_right(images), labels))


def build_mobilenetv2() -> tf.keras.Model:
    """MobileNetV2 transfer learning baseline (scaled to [-1, 1] internally)."""
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def train_mobilenetv2(
    train_data: tf.data.Dataset,
    val_data: tf.data.Dataset,
    output_dir: Path,
) -> Path:
    """Train MobileNetV2 head (6 epochs) and fine-tune last 30 layers (8 epochs)."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    ckpt_path = output_dir / "mobilenet_baseline.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(ckpt_path), monitor="val_accuracy", mode="max", save_best_only=True
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=3, restore_best_weights=True
    )

    model = build_mobilenetv2()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_data, validation_data=val_data, epochs=6, callbacks=[checkpoint, early_stop], verbose=2)

    # Fine-tune top 30 layers while keeping BatchNormalization frozen
    model = tf.keras.models.load_model(ckpt_path)
    base = model.get_layer("mobilenetv2_1.00_224")
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    _freeze_batch_norm(base)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_data, validation_data=val_data, epochs=8, callbacks=[checkpoint, early_stop], verbose=2)
    return ckpt_path


def build_efficientnetb0() -> tf.keras.Model:
    """EfficientNetB0 with gentle camera-realistic augmentation (expects 0-255 pixels)."""
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.04)(x)
    x = tf.keras.layers.RandomBrightness(0.08)(x)
    x = tf.keras.layers.RandomContrast(0.10)(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def train_efficientnetb0(
    train_data: tf.data.Dataset,
    val_data: tf.data.Dataset,
    class_weights: Dict[int, float],
    output_dir: Path,
) -> Path:
    """Three-stage EfficientNetB0 training: head -> class-weighted fine-tune -> unweighted continued fine-tune."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    ckpt_path = output_dir / "efficientnet_best.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(ckpt_path), monitor="val_accuracy", mode="max", save_best_only=True
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", mode="max", patience=3, restore_best_weights=True
    )
    scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
    )

    # Stage 1: Head training (class-weighted)
    model = build_efficientnetb0()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=6,
        class_weight=class_weights,
        callbacks=[checkpoint, early_stop, scheduler],
        verbose=2,
    )

    # Stage 2: Fine-tune upper 60 layers (class-weighted)
    model = tf.keras.models.load_model(ckpt_path)
    base = model.get_layer("efficientnetb0")
    base.trainable = True
    for layer in base.layers[:-60]:
        layer.trainable = False
    _freeze_batch_norm(base)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(2e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=10,
        class_weight=class_weights,
        callbacks=[checkpoint, early_stop, scheduler],
        verbose=2,
    )

    # Stage 3: Continued fine-tuning of upper 100 layers (unweighted loss for overall accuracy)
    model = tf.keras.models.load_model(ckpt_path)
    base = model.get_layer("efficientnetb0")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-100:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cont_ckpt = output_dir / "efficientnet_continued_best.keras"
    cont_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(cont_ckpt), monitor="val_accuracy", mode="max", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "efficientnet_continued_history.csv")),
    ]
    model.fit(train_data, validation_data=val_data, epochs=15, callbacks=cont_callbacks, verbose=2)
    return cont_ckpt


def build_convnext_tiny() -> Tuple[tf.keras.Model, tf.keras.Model]:
    """ConvNeXt-Tiny backbone with float32 classification head (compatible with mixed_float16)."""
    base = tf.keras.applications.ConvNeXtTiny(
        weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3), pooling="avg"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.03)(x)
    x = tf.keras.layers.RandomContrast(0.10)(x)
    x = base(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs), base


def train_convnext_tiny(
    train_data: tf.data.Dataset,
    val_data: tf.data.Dataset,
    test_data: tf.data.Dataset,
    output_dir: Path,
) -> Path:
    """Train ConvNeXt-Tiny head (6 epochs) + AdamW full fine-tuning (18 epochs) and save TTA probabilities."""
    tf.keras.utils.set_random_seed(CONVNEXT_SEED)
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

    ckpt_path = output_dir / "convnext_best.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(ckpt_path), monitor="val_accuracy", mode="max", save_best_only=True
    )

    model, base = build_convnext_tiny()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=6,
        verbose=2,
        callbacks=[
            checkpoint,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=2, restore_best_weights=True
            ),
            tf.keras.callbacks.CSVLogger(str(output_dir / "convnext_head_history.csv")),
        ],
    )

    # Fine-tune full backbone with AdamW + weight decay + gradient clipping
    base.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-5, weight_decay=1e-4, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=18,
        verbose=2,
        callbacks=[
            checkpoint,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
            ),
            tf.keras.callbacks.CSVLogger(str(output_dir / "convnext_fine_history.csv")),
        ],
    )

    model.load_weights(ckpt_path)
    val_probs = model.predict(val_data, verbose=0)
    test_probs = model.predict(test_data, verbose=0)
    val_tta = (val_probs + model.predict(flipped_dataset(val_data), verbose=0)) / 2
    test_tta = (test_probs + model.predict(flipped_dataset(test_data), verbose=0)) / 2

    np.savez(
        output_dir / "convnext_probabilities.npz",
        validation=val_probs,
        test=test_probs,
        validation_tta=val_tta,
        test_tta=test_tta,
    )
    return ckpt_path


def save_eval_artifacts(
    model_path: Path,
    val_data: tf.data.Dataset,
    val_labels: np.ndarray,
    output_dir: Path,
    prefix: str,
) -> float:
    """Evaluate a saved Keras model and persist its classification report and confusion matrix."""
    model = tf.keras.models.load_model(model_path, compile=False)
    probs = model.predict(val_data, verbose=0)
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(val_labels, preds))

    report = classification_report(
        val_labels, preds, labels=range(NUM_CLASSES), target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / f"{prefix}_report.csv")
    pd.DataFrame(
        confusion_matrix(val_labels, preds), index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    with open(output_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"model": prefix, "val_accuracy": acc, "n_val": int(len(val_labels))}, f, indent=2)
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN models for building damage classification.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Folder containing train/, test/, sample_submission.csv")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR, help="Folder to save checkpoints and probabilities")
    parser.add_argument("--model", choices=["mobilenet", "efficientnet", "convnext", "all"], default="all")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows = build_stratified_split(args.data_dir / "train")
    train_rows.to_csv(args.output_dir / "training_split.csv", index=False)
    val_rows.to_csv(args.output_dir / "validation_split.csv", index=False)
    _, test_rows = build_test_dataframe(args.data_dir)

    train_data = make_tf_dataset(train_rows, training=True, cache=True)
    val_data = make_tf_dataset(val_rows, cache=True)
    test_data = make_tf_dataset(test_rows)
    val_labels = val_rows["label"].to_numpy()
    class_weights = compute_class_weights(train_rows)

    if args.model in ("mobilenet", "all"):
        ckpt = train_mobilenetv2(train_data, val_data, args.output_dir)
        acc = save_eval_artifacts(ckpt, val_data, val_labels, args.output_dir, "mobilenet")
        print(f"MobileNetV2 validation accuracy: {acc:.2%}")
        tf.keras.backend.clear_session()
        gc.collect()

    if args.model in ("efficientnet", "all"):
        ckpt = train_efficientnetb0(train_data, val_data, class_weights, args.output_dir)
        acc = save_eval_artifacts(ckpt, val_data, val_labels, args.output_dir, "efficientnet")
        eff_model = tf.keras.models.load_model(ckpt, compile=False)
        np.savez(
            args.output_dir / "efficientnet_probabilities.npz",
            validation=eff_model.predict(val_data, verbose=0),
            test=eff_model.predict(test_data, verbose=0),
        )
        print(f"EfficientNetB0 (continued) validation accuracy: {acc:.2%}")
        del eff_model
        tf.keras.backend.clear_session()
        gc.collect()

    if args.model in ("convnext", "all"):
        ckpt = train_convnext_tiny(train_data, val_data, test_data, args.output_dir)
        acc = save_eval_artifacts(ckpt, val_data, val_labels, args.output_dir, "convnext")
        print(f"ConvNeXt-Tiny validation accuracy: {acc:.2%}")


if __name__ == "__main__":
    main()
