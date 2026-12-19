"""Five-fold CV on frozen DINOv2 embeddings and multi-family probability ensembling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from configs.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATA_DIR,
    NUM_CLASSES,
    NUM_CV_FOLDS,
    RANDOM_SEED,
)
from src.data import validate_and_save_submission, verify_no_exact_duplicates


def combine_global_and_patch(global_feats: np.ndarray, patch_feats: np.ndarray) -> np.ndarray:
    """L2-normalize global CLS and mean-pooled patch embeddings, concatenate, and re-normalize."""
    return normalize(np.concatenate([normalize(global_feats), normalize(patch_feats)], axis=1))


def run_cv_experiment(
    X: np.ndarray,
    y: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    make_clf,
    label: str,
) -> Tuple[float, list, list[float], np.ndarray]:
    """Run stratified K-fold CV and return (oof_accuracy, fold_models, fold_scores, oof_probs)."""
    models, fold_scores = [], []
    oof_probs = np.zeros((len(y), NUM_CLASSES))
    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        clf = make_clf()
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[va_idx])
        oof_probs[va_idx] = probs
        score = float(accuracy_score(y[va_idx], probs.argmax(axis=1)))
        fold_scores.append(score)
        models.append(clf)
        print(f"{label} fold {fold_idx}: {score:.2%}")
    oof_acc = float(accuracy_score(y, oof_probs.argmax(axis=1)))
    print(f"{label} overall OOF accuracy: {oof_acc:.2%}")
    return oof_acc, models, fold_scores, oof_probs


def main() -> None:
    parser = argparse.ArgumentParser(description="5-fold CV classifiers and multi-model ensembling.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    out_dir = args.artifacts_dir
    train_rows = pd.read_csv(out_dir / "training_split.csv")
    val_rows = pd.read_csv(out_dir / "validation_split.csv")
    verify_no_exact_duplicates(train_rows, val_rows)

    y_train = train_rows["label"].to_numpy()
    y_val = val_rows["label"].to_numpy()
    folds = list(StratifiedKFold(n_splits=NUM_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED).split(y_train, y_train))

    X_train = normalize(np.load(out_dir / "dino_train_features.npy"))
    X_val = normalize(np.load(out_dir / "dino_validation_features.npy"))
    X_test = normalize(np.load(out_dir / "dino_test_features.npy"))

    # 1. Logistic Regression hyperparameter selection via 5-fold CV
    lr_runs = {}
    for c_val in [1.0, 10.0, 100.0]:
        lr_runs[c_val] = run_cv_experiment(
            X_train,
            y_train,
            folds,
            lambda c=c_val: LogisticRegression(C=c, max_iter=2000),
            f"LogReg C={c_val:g}",
        )
    best_lr_c = max(lr_runs, key=lambda c: lr_runs[c][0])
    lr_cv_acc, lr_models, lr_fold_scores, lr_oof = lr_runs[best_lr_c]
    lr_val = np.mean([m.predict_proba(X_val) for m in lr_models], axis=0)
    lr_test = np.mean([m.predict_proba(X_test) for m in lr_models], axis=0)
    joblib.dump(lr_models, out_dir / "dino_five_fold_models.joblib")

    # 2. RBF SVM hyperparameter selection via 5-fold CV
    svm_runs = {}
    for c_val in [1.0, 10.0]:
        svm_runs[c_val] = run_cv_experiment(
            X_train,
            y_train,
            folds,
            lambda c=c_val: SVC(C=c, kernel="rbf", gamma="scale", probability=True, random_state=RANDOM_SEED),
            f"SVM C={c_val:g}",
        )
    best_svm_c = max(svm_runs, key=lambda c: svm_runs[c][0])
    svm_cv_acc, svm_models, svm_fold_scores, svm_oof = svm_runs[best_svm_c]
    svm_val = np.mean([m.predict_proba(X_val) for m in svm_models], axis=0)
    svm_test = np.mean([m.predict_proba(X_test) for m in svm_models], axis=0)
    joblib.dump(svm_models, out_dir / "dino_svm_five_fold_models.joblib")

    # 3. Optional Global + Patch comparison if patch features exist
    patch_file = out_dir / "dino_train_patch_features.npy"
    patch_cv_acc = None
    patch_val = patch_test = None
    if patch_file.is_file():
        Xp_train = combine_global_and_patch(
            np.load(out_dir / "dino_train_features.npy"), np.load(out_dir / "dino_train_patch_features.npy")
        )
        Xp_val = combine_global_and_patch(
            np.load(out_dir / "dino_validation_features.npy"), np.load(out_dir / "dino_validation_patch_features.npy")
        )
        Xp_test = combine_global_and_patch(
            np.load(out_dir / "dino_test_features.npy"), np.load(out_dir / "dino_test_patch_features.npy")
        )
        patch_cv_acc, patch_models, _, _ = run_cv_experiment(
            Xp_train,
            y_train,
            folds,
            lambda c=best_svm_c: SVC(C=c, kernel="rbf", gamma="scale", probability=True, random_state=RANDOM_SEED),
            "Global+Patch SVM",
        )
        patch_val = np.mean([m.predict_proba(Xp_val) for m in patch_models], axis=0)
        patch_test = np.mean([m.predict_proba(Xp_test) for m in patch_models], axis=0)
        joblib.dump(patch_models, out_dir / "dino_patch_five_fold_models.joblib")

    # 4. Multi-family probability ensembling
    convnext = np.load(out_dir / "convnext_probabilities.npz")
    efficientnet = np.load(out_dir / "efficientnet_probabilities.npz")

    candidates: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "DINOv2 LogReg 5-fold": (lr_val, lr_test),
        "DINOv2 LogReg 5-fold + ConvNeXt TTA": (
            (lr_val + convnext["validation_tta"]) / 2,
            (lr_test + convnext["test_tta"]) / 2,
        ),
        "DINOv2 LogReg + ConvNeXt TTA + EfficientNet": (
            (lr_val + convnext["validation_tta"] + efficientnet["validation"]) / 3,
            (lr_test + convnext["test_tta"] + efficientnet["test"]) / 3,
        ),
        "DINOv2 SVM 5-fold + ConvNeXt TTA": (
            (svm_val + convnext["validation_tta"]) / 2,
            (svm_test + convnext["test_tta"]) / 2,
        ),
        "DINOv2 LogReg/SVM + 2x ConvNeXt TTA": (
            (lr_val + svm_val + 2 * convnext["validation_tta"]) / 4,
            (lr_test + svm_test + 2 * convnext["test_tta"]) / 4,
        ),
    }
    if patch_val is not None and patch_test is not None:
        candidates["DINOv2 Global+Patch SVM + ConvNeXt TTA"] = (
            (patch_val + convnext["validation_tta"]) / 2,
            (patch_test + convnext["test_tta"]) / 2,
        )

    scores = {name: float(accuracy_score(y_val, val.argmax(axis=1))) for name, (val, _) in candidates.items()}
    best_name = max(scores, key=scores.get)
    best_val, best_test = candidates[best_name]
    best_acc = scores[best_name]

    sample_sub = pd.read_csv(args.data_dir / "sample_submission.csv")
    validate_and_save_submission(
        sample_sub,
        best_test.argmax(axis=1),
        args.data_dir / "test",
        out_dir / "submission_final_ensemble.csv",
    )

    preds = best_val.argmax(axis=1)
    pd.DataFrame(list(scores.items()), columns=["method", "holdout_accuracy"]).to_csv(
        out_dir / "ensemble_comparison.csv", index=False
    )
    report = classification_report(
        y_val, preds, labels=range(NUM_CLASSES), target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(out_dir / "ensemble_classification_report.csv")
    pd.DataFrame(confusion_matrix(y_val, preds), index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
        out_dir / "ensemble_confusion_matrix.csv"
    )
    with open(out_dir / "ensemble_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_ensemble": best_name,
                "holdout_accuracy": best_acc,
                "correct_holdout": int((preds == y_val).sum()),
                "total_holdout": int(len(y_val)),
                "lr_cv_accuracy": lr_cv_acc,
                "lr_best_C": best_lr_c,
                "svm_cv_accuracy": svm_cv_acc,
                "svm_best_C": best_svm_c,
                "patch_svm_cv_accuracy": patch_cv_acc,
            },
            f,
            indent=2,
        )

    print(f"Best ensemble: {best_name} | Holdout accuracy: {best_acc:.2%}")


if __name__ == "__main__":
    main()
