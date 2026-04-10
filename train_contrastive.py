from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import InputExample, losses
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from plagiarism_core import FEATURE_ORDER, compute_pair_representation, load_sentence_transformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contrastive span-level training for semantic plagiarism detection")
    parser.add_argument("--dataset", default="pan_span_dataset_balanced.csv")
    parser.add_argument("--base-model", default="all-mpnet-base-v2")
    parser.add_argument("--output-dir", default="artifacts/contrastive_model")
    parser.add_argument("--classifier-path", default="artifacts/adaptive_classifier.pkl")
    parser.add_argument("--metrics-path", default="artifacts/contrastive_metrics.json")
    parser.add_argument("--predictions-path", default="artifacts/model_predictions_contrastive.csv")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train-pairs", type=int, default=4000)
    parser.add_argument("--max-feature-rows", type=int, default=0)
    parser.add_argument("--hard-negative-ratio", type=float, default=1.0)
    parser.add_argument("--easy-negative-ratio", type=float, default=0.35)
    parser.add_argument("--sentence-limit", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    return parser.parse_args()


def sample_training_pairs(
    train_df: pd.DataFrame,
    base_model,
    max_train_pairs: int,
    hard_negative_ratio: float,
    easy_negative_ratio: float,
    random_state: int,
) -> pd.DataFrame:
    positives = train_df[train_df["label"] == 1].copy()
    negatives = train_df[train_df["label"] == 0].copy()

    if positives.empty or negatives.empty:
        raise ValueError("Training data must contain both positive and negative pairs.")

    positive_budget = min(len(positives), max_train_pairs // 2)
    positives = positives.sample(n=positive_budget, random_state=random_state)

    negative_budget = min(len(negatives), max_train_pairs - len(positives))
    negative_embeddings = base_model.encode(
        negatives[["text1", "text2"]].astype(str).values.flatten().tolist(),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    left = negative_embeddings[0::2]
    right = negative_embeddings[1::2]
    negatives["pair_similarity"] = (left * right).sum(axis=1)

    hard_budget = min(int(len(positives) * hard_negative_ratio), negative_budget)
    hard_negatives = negatives.sort_values("pair_similarity", ascending=False).head(hard_budget)

    remaining_budget = negative_budget - len(hard_negatives)
    remaining_pool = negatives.drop(index=hard_negatives.index)
    easy_budget = min(int(len(positives) * easy_negative_ratio), remaining_budget, len(remaining_pool))
    if easy_budget > 0:
        easy_negatives = remaining_pool.sample(n=easy_budget, random_state=random_state)
    else:
        easy_negatives = remaining_pool.head(0)

    mined = pd.concat([positives, hard_negatives, easy_negatives], ignore_index=True)
    return mined.sample(frac=1.0, random_state=random_state).drop(columns=["pair_similarity"], errors="ignore")


def build_examples(df: pd.DataFrame) -> list[InputExample]:
    return [
        InputExample(texts=[str(row.text1), str(row.text2)], label=float(row.label))
        for row in df.itertuples(index=False)
    ]


def maybe_limit_frame(df: pd.DataFrame, limit: int, random_state: int) -> pd.DataFrame:
    if limit and limit > 0 and len(df) > limit:
        return df.sample(n=limit, random_state=random_state)
    return df


def compute_feature_frame(
    df: pd.DataFrame,
    model,
    sentence_limit: int,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for row in df.itertuples(index=False):
        rep = compute_pair_representation(
            model=model,
            text1=row.text1,
            text2=row.text2,
            sentence_limit=sentence_limit,
            highlight_threshold=0.35,
            top_k_alignments=8,
        )
        feature_row = {name: rep["features"][name] for name in FEATURE_ORDER}
        feature_row["label"] = int(row.label)
        feature_row["text1"] = row.text1
        feature_row["text2"] = row.text2
        rows.append(feature_row)
    return pd.DataFrame(rows)


def tune_probability_threshold(probabilities: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metrics: dict[str, float] | None = None

    for threshold in np.arange(0.30, 0.75, 0.01):
        preds = (probabilities >= threshold).astype(int)
        acc = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        metrics = {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        if best_metrics is None or metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics

    assert best_metrics is not None
    return best_threshold, best_metrics


def main() -> None:
    args = parse_args()

    dataset = pd.read_csv(args.dataset)
    train_df, temp_df = train_test_split(
        dataset,
        test_size=0.30,
        stratify=dataset["label"],
        random_state=args.random_state,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=args.random_state,
    )

    print("Train/Val/Test sizes:", len(train_df), len(val_df), len(test_df))

    base_model = load_sentence_transformer(args.base_model, local_files_only=args.local_files_only)
    mined_train_df = sample_training_pairs(
        train_df=train_df,
        base_model=base_model,
        max_train_pairs=args.max_train_pairs,
        hard_negative_ratio=args.hard_negative_ratio,
        easy_negative_ratio=args.easy_negative_ratio,
        random_state=args.random_state,
    )
    print("Training pairs after hard-negative mining:", len(mined_train_df))

    train_examples = build_examples(mined_train_df)
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.ContrastiveLoss(model=base_model)

    output_dir = Path(args.output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    base_model.fit(
        train_objectives=[(train_loader, loss)],
        epochs=args.epochs,
        warmup_steps=max(1, len(train_loader) // 10),
        show_progress_bar=True,
        output_path=str(output_dir),
    )

    tuned_model = load_sentence_transformer(str(output_dir), local_files_only=True)

    train_feature_df = maybe_limit_frame(train_df, args.max_feature_rows, args.random_state)
    val_feature_df = maybe_limit_frame(val_df, args.max_feature_rows, args.random_state)
    test_feature_df = maybe_limit_frame(test_df, args.max_feature_rows, args.random_state)

    train_features = compute_feature_frame(train_feature_df, tuned_model, args.sentence_limit)
    val_features = compute_feature_frame(val_feature_df, tuned_model, args.sentence_limit)
    test_features = compute_feature_frame(test_feature_df, tuned_model, args.sentence_limit)

    X_train = train_features[FEATURE_ORDER].to_numpy()
    y_train = train_features["label"].to_numpy()
    X_val = val_features[FEATURE_ORDER].to_numpy()
    y_val = val_features["label"].to_numpy()
    X_test = test_features[FEATURE_ORDER].to_numpy()
    y_test = test_features["label"].to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    classifier = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.random_state)
    classifier.fit(X_train_scaled, y_train)

    val_probs = classifier.predict_proba(X_val_scaled)[:, 1]
    best_threshold, val_metrics = tune_probability_threshold(val_probs, y_val)

    test_probs = classifier.predict_proba(X_test_scaled)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)
    test_accuracy = accuracy_score(y_test, test_preds)
    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
        y_test,
        test_preds,
        average="binary",
        zero_division=0,
    )

    classifier_bundle = {
        "classifier": classifier,
        "scaler": scaler,
        "threshold": best_threshold,
        "feature_order": FEATURE_ORDER,
        "base_model_name": args.base_model,
        "contrastive_model_dir": str(output_dir),
    }
    classifier_path = Path(args.classifier_path)
    classifier_path.parent.mkdir(parents=True, exist_ok=True)
    with classifier_path.open("wb") as handle:
        pickle.dump(classifier_bundle, handle)

    prediction_export = test_feature_df.copy()
    prediction_export["probability"] = test_probs
    prediction_export["prediction"] = test_preds
    prediction_export.to_csv(args.predictions_path, index=False)

    metrics = {
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "mined_train_pairs": len(mined_train_df),
        "hard_negative_ratio": args.hard_negative_ratio,
        "adaptive_threshold": round(best_threshold, 4),
        "validation_metrics": {key: round(value, 4) for key, value in val_metrics.items()},
        "test_metrics": {
            "accuracy": round(float(test_accuracy), 4),
            "precision": round(float(test_precision), 4),
            "recall": round(float(test_recall), 4),
            "f1": round(float(test_f1), 4),
        },
        "classification_report": classification_report(y_test, test_preds, output_dict=True, zero_division=0),
    }
    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nContrastive training complete.")
    print(json.dumps(metrics["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
