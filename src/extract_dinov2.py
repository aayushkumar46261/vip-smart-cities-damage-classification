"""Extract frozen DINOv2-base global (CLS) and local patch embeddings with flip TTA.

Run in a fresh process after TensorFlow training to keep GPU memory clean.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModel

from configs.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DINOV2_BATCH_SIZE,
    DINOV2_MODEL_ID,
    RANDOM_SEED,
)


def extract_dinov2_embeddings(
    paths: list[str],
    processor: AutoImageProcessor,
    model: AutoModel,
    device: str,
    mode: Literal["cls", "patch"] = "cls",
    batch_size: int = DINOV2_BATCH_SIZE,
) -> np.ndarray:
    """Extract L2-unnormalized 2-view (original + horizontal mirror) DINOv2 embeddings."""
    feature_batches: list[np.ndarray] = []
    for start in tqdm(range(0, len(paths), batch_size), desc=f"DINOv2 ({mode})"):
        images = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
        views = [images, [ImageOps.mirror(img) for img in images]]
        view_features = []
        for view in views:
            pixels = processor(images=view, return_tensors="pt")["pixel_values"].to(device)
            with torch.inference_mode(), torch.autocast(
                device_type=device, dtype=torch.float16, enabled=(device == "cuda")
            ):
                tokens = model(pixel_values=pixels).last_hidden_state
                if mode == "cls":
                    emb = tokens[:, 0].float()
                else:
                    emb = tokens[:, 1:].mean(dim=1).float()
                view_features.append(emb)
        feature_batches.append(torch.stack(view_features).mean(0).cpu().numpy())
    return np.concatenate(feature_batches, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen DINOv2-base features.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--model-id", type=str, default=DINOV2_MODEL_ID)
    parser.add_argument("--include-patch", action="store_true", help="Also extract mean-pooled local patch tokens.")
    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(args.model_id)
    model = AutoModel.from_pretrained(args.model_id).to(device).eval()
    print(f"Feature extractor: {args.model_id} | Device: {device}")

    train_rows = pd.read_csv(args.artifacts_dir / "training_split.csv")
    val_rows = pd.read_csv(args.artifacts_dir / "validation_split.csv")
    sample_sub = pd.read_csv(args.data_dir / "sample_submission.csv")
    test_paths = [str(args.data_dir / "test" / name) for name in sample_sub["ID"]]

    splits = {
        "train": train_rows["path"].tolist(),
        "validation": val_rows["path"].tolist(),
        "test": test_paths,
    }

    for split_name, paths in splits.items():
        cls_emb = extract_dinov2_embeddings(paths, processor, model, device, mode="cls")
        np.save(args.artifacts_dir / f"dino_{split_name}_features.npy", cls_emb)
        if args.include_patch:
            patch_emb = extract_dinov2_embeddings(paths, processor, model, device, mode="patch")
            np.save(args.artifacts_dir / f"dino_{split_name}_patch_features.npy", patch_emb)
    print("DINOv2 feature extraction complete.")


if __name__ == "__main__":
    main()
