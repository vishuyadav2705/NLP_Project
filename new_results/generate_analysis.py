from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "new_results"
os.environ.setdefault("MPLCONFIGDIR", str(OUT_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def ensure_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def apply_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 200,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    )


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def make_label_distribution_plot(label_counts: dict[int, int], out_path: Path) -> None:
    labels = [f"Label {k}" for k in sorted(label_counts)]
    values = [label_counts[k] for k in sorted(label_counts)]
    colors = ["#7bb7b2", "#ef8a62"]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.set_title("Balanced Label Distribution")
    ax.set_ylabel("Rows")
    ax.set_xlabel("Class")
    ax.grid(axis="y", alpha=0.25)
    ax.grid(axis="x", visible=False)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.01, f"{value:,}",
                ha="center", va="bottom", fontweight="bold")
    save_figure(out_path)


def make_span_length_plot(dataset: pd.DataFrame, out_path: Path) -> None:
    text1_lengths = dataset["text1"].astype(str).str.len()
    text2_lengths = dataset["text2"].astype(str).str.len()

    clip_1 = float(text1_lengths.quantile(0.99))
    clip_2 = float(text2_lengths.quantile(0.99))
    clipped_1 = text1_lengths.clip(upper=clip_1)
    clipped_2 = text2_lengths.clip(upper=clip_2)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    bins = 30
    ax.hist(clipped_1, bins=bins, alpha=0.65, label=f"text1 spans (<= {clip_1:.0f})", color="#3c9d98")
    ax.hist(clipped_2, bins=bins, alpha=0.55, label=f"text2 spans (<= {clip_2:.0f})", color="#ef8a62")
    ax.set_title("Span Length Distribution")
    ax.set_xlabel("Characters per span")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.grid(axis="x", alpha=0.08)
    save_figure(out_path)


def make_similarity_distribution_plot(predictions: pd.DataFrame, out_path: Path) -> None:
    neg = predictions.loc[predictions["label"] == 0, "similarity"]
    pos = predictions.loc[predictions["label"] == 1, "similarity"]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.hist(neg, bins=24, alpha=0.65, color="#3c9d98", label="Negative pairs")
    ax.hist(pos, bins=24, alpha=0.55, color="#ef8a62", label="Positive pairs")
    ax.axvline(0.65, color="#2f4858", linestyle="--", linewidth=1.7, label="Configured threshold 0.65")
    ax.axvline(0.66, color="#7a4f9a", linestyle=":", linewidth=1.7, label="Best scan threshold 0.66")
    ax.set_title("Similarity Score Distribution by Class")
    ax.set_xlabel("Normalized similarity")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.grid(axis="x", alpha=0.08)
    save_figure(out_path)


def make_threshold_sweep_plot(threshold_rows: list[dict], out_path: Path) -> None:
    df = pd.DataFrame(threshold_rows)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(df["threshold"], df["accuracy"], marker="o", linewidth=2.2, label="Accuracy", color="#169c89")
    ax.plot(df["threshold"], df["f1"], marker="s", linewidth=2.0, label="F1", color="#ef8a62")
    ax.plot(df["threshold"], df["recall"], marker="^", linewidth=1.8, label="Recall", color="#3f7cac")
    best = df.loc[df["accuracy"].idxmax()]
    ax.axvline(best["threshold"], color="#2f4858", linestyle="--", linewidth=1.4)
    ax.annotate(
        f"Best accuracy @ {best['threshold']:.2f}",
        xy=(best["threshold"], best["accuracy"]),
        xytext=(best["threshold"] + 0.015, best["accuracy"] - 0.08),
        arrowprops={"arrowstyle": "->", "color": "#2f4858"},
        fontsize=10,
    )
    ax.set_title("Threshold Sweep")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0.45, 1.01)
    ax.legend()
    ax.grid(alpha=0.22)
    save_figure(out_path)


def make_confusion_matrix_plot(matrix: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(matrix, cmap="YlGnBu")
    ax.set_title("Confusion Matrix")
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])

    threshold = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "#16323c"
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", color=color, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(out_path)


def main() -> None:
    ensure_dir()
    apply_plot_style()

    dataset = pd.read_csv(ROOT / "pan_span_dataset_balanced.csv", usecols=["text1", "text2", "label"])
    predictions = pd.read_csv(ROOT / "model_predictions_advanced.csv")

    dataset_stats = {
        "rows": int(len(dataset)),
        "label_counts": {str(k): int(v) for k, v in dataset["label"].value_counts().sort_index().items()},
    }
    for col in ["text1", "text2"]:
        lengths = dataset[col].astype(str).str.len()
        sentence_counts = dataset[col].astype(str).str.count(r"[.!?]") + 1
        dataset_stats[col] = {
            "length_mean": round(float(lengths.mean()), 2),
            "length_median": int(lengths.median()),
            "length_p95": int(lengths.quantile(0.95)),
            "sentences_mean": round(float(sentence_counts.mean()), 2),
            "sentences_median": int(sentence_counts.median()),
            "sentences_p95": int(sentence_counts.quantile(0.95)),
        }

    y_true = predictions["label"].to_numpy()
    y_pred = predictions["prediction"].to_numpy()
    similarity = predictions["similarity"].to_numpy()
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        "model_name": "all-mpnet-base-v2",
        "configured_threshold": 0.65,
        "evaluated_rows": int(len(predictions)),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "similarity": {
            "min": round(float(np.min(similarity)), 4),
            "mean": round(float(np.mean(similarity)), 4),
            "median": round(float(np.median(similarity)), 4),
            "max": round(float(np.max(similarity)), 4),
        },
        "by_label": {},
    }
    for label in [0, 1]:
        vals = predictions.loc[predictions["label"] == label, "similarity"]
        metrics["by_label"][str(label)] = {
            "mean": round(float(vals.mean()), 4),
            "median": round(float(vals.median()), 4),
            "p10": round(float(vals.quantile(0.10)), 4),
            "p90": round(float(vals.quantile(0.90)), 4),
        }

    threshold_rows = []
    best_row = None
    for t in np.arange(0.40, 0.80, 0.02):
        pred_t = (similarity > t).astype(int)
        acc_t = accuracy_score(y_true, pred_t)
        p_t, r_t, f1_t, _ = precision_recall_fscore_support(y_true, pred_t, average="binary", zero_division=0)
        row = {
            "threshold": round(float(t), 2),
            "accuracy": round(float(acc_t), 4),
            "precision": round(float(p_t), 4),
            "recall": round(float(r_t), 4),
            "f1": round(float(f1_t), 4),
        }
        threshold_rows.append(row)
        if best_row is None or row["accuracy"] > best_row["accuracy"]:
            best_row = row
    metrics["best_threshold_scan"] = best_row

    false_positives = (
        predictions[(predictions["label"] == 0) & (predictions["prediction"] == 1)]
        .sort_values("similarity", ascending=False)
        .head(5)[["similarity", "text1", "text2"]]
        .copy()
    )
    false_negatives = (
        predictions[(predictions["label"] == 1) & (predictions["prediction"] == 0)]
        .sort_values("similarity", ascending=True)
        .head(5)[["similarity", "text1", "text2"]]
        .copy()
    )
    for frame in [false_positives, false_negatives]:
        for col in ["text1", "text2"]:
            frame[col] = frame[col].astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 240)

    save_json(OUT_DIR / "metrics.json", {"dataset": dataset_stats, "model": metrics})
    pd.DataFrame(threshold_rows).to_csv(OUT_DIR / "threshold_sweep.csv", index=False)
    false_positives.to_csv(OUT_DIR / "false_positives.csv", index=False)
    false_negatives.to_csv(OUT_DIR / "false_negatives.csv", index=False)

    label_counts = {int(k): int(v) for k, v in dataset["label"].value_counts().sort_index().items()}
    make_label_distribution_plot(label_counts, OUT_DIR / "dataset_label_distribution.png")
    make_span_length_plot(dataset, OUT_DIR / "span_length_distribution.png")
    make_similarity_distribution_plot(predictions, OUT_DIR / "similarity_distribution.png")
    make_threshold_sweep_plot(threshold_rows, OUT_DIR / "threshold_sweep.png")
    make_confusion_matrix_plot(cm, OUT_DIR / "confusion_matrix.png")


if __name__ == "__main__":
    main()
