from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer, util


TOKEN_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)
SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+")


def normalize_cosine(score: float) -> float:
    return float((score + 1.0) / 2.0)


def split_sentences(text: str, min_chars: int = 20, max_sentences: int | None = None) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in SENTENCE_SPLIT_PATTERN.split(str(text))
        if len(sentence.strip()) >= min_chars
    ]
    if max_sentences is not None:
        return sentences[:max_sentences]
    return sentences


def token_set(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_PATTERN.findall(str(text))}


def lexical_jaccard(text1: str, text2: str) -> float:
    left = token_set(text1)
    right = token_set(text2)
    if not left or not right:
        return 0.0
    return float(len(left & right) / len(left | right))


def safe_ratio(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    return float(min(a, b) / max(a, b))


@dataclass
class AlignmentResult:
    alignments: list[dict[str, Any]]
    mean_best_forward: float
    mean_best_backward: float
    max_alignment: float
    coverage_forward: float
    coverage_backward: float
    sentence_count_1: int
    sentence_count_2: int


def greedy_alignment(
    sim_matrix: np.ndarray,
    sents1: list[str],
    sents2: list[str],
    min_similarity: float = 0.35,
    top_k: int = 8,
) -> AlignmentResult:
    if sim_matrix.size == 0:
        return AlignmentResult([], 0.0, 0.0, 0.0, 0.0, 0.0, len(sents1), len(sents2))

    best_forward = sim_matrix.max(axis=1)
    best_backward = sim_matrix.max(axis=0)

    candidate_pairs: list[tuple[int, int, float]] = []
    for i in range(sim_matrix.shape[0]):
        for j in range(sim_matrix.shape[1]):
            score = float(sim_matrix[i, j])
            if score >= min_similarity:
                candidate_pairs.append((i, j, score))
    candidate_pairs.sort(key=lambda item: item[2], reverse=True)

    used_left: set[int] = set()
    used_right: set[int] = set()
    alignments: list[dict[str, Any]] = []

    for i, j, score in candidate_pairs:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        alignments.append(
            {
                "text1_sentence": sents1[i],
                "text2_sentence": sents2[j],
                "similarity": round(normalize_cosine(score), 4),
                "raw_similarity": round(score, 4),
                "text1_index": i,
                "text2_index": j,
            }
        )
        if len(alignments) >= top_k:
            break

    return AlignmentResult(
        alignments=alignments,
        mean_best_forward=float(best_forward.mean()) if len(best_forward) else 0.0,
        mean_best_backward=float(best_backward.mean()) if len(best_backward) else 0.0,
        max_alignment=float(sim_matrix.max()),
        coverage_forward=float(np.mean(best_forward >= 0.55)) if len(best_forward) else 0.0,
        coverage_backward=float(np.mean(best_backward >= 0.55)) if len(best_backward) else 0.0,
        sentence_count_1=len(sents1),
        sentence_count_2=len(sents2),
    )


def compute_pair_representation(
    model: SentenceTransformer,
    text1: str,
    text2: str,
    sentence_limit: int = 8,
    highlight_threshold: float = 0.35,
    top_k_alignments: int = 8,
) -> dict[str, Any]:
    span_embeddings = model.encode(
        [str(text1), str(text2)],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    span_cosine = float(np.dot(span_embeddings[0], span_embeddings[1]))

    sents1 = split_sentences(text1, max_sentences=sentence_limit)
    sents2 = split_sentences(text2, max_sentences=sentence_limit)

    if sents1 and sents2:
        sentence_embeddings = model.encode(
            sents1 + sents2,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        left = sentence_embeddings[: len(sents1)]
        right = sentence_embeddings[len(sents1) :]
        sim_matrix = np.asarray(util.cos_sim(left, right).cpu())
        alignment = greedy_alignment(
            sim_matrix=sim_matrix,
            sents1=sents1,
            sents2=sents2,
            min_similarity=highlight_threshold,
            top_k=top_k_alignments,
        )
    else:
        alignment = AlignmentResult([], 0.0, 0.0, 0.0, 0.0, 0.0, len(sents1), len(sents2))

    features = {
        "span_cosine": span_cosine,
        "span_similarity": normalize_cosine(span_cosine),
        "alignment_mean_forward": normalize_cosine(alignment.mean_best_forward),
        "alignment_mean_backward": normalize_cosine(alignment.mean_best_backward),
        "alignment_max": normalize_cosine(alignment.max_alignment),
        "coverage_forward": alignment.coverage_forward,
        "coverage_backward": alignment.coverage_backward,
        "lexical_jaccard": lexical_jaccard(text1, text2),
        "length_ratio": safe_ratio(len(str(text1)), len(str(text2))),
        "sentence_ratio": safe_ratio(alignment.sentence_count_1, alignment.sentence_count_2),
        "sentence_count_1": float(alignment.sentence_count_1),
        "sentence_count_2": float(alignment.sentence_count_2),
    }

    return {
        "features": features,
        "alignments": alignment.alignments,
        "sentence_count_1": alignment.sentence_count_1,
        "sentence_count_2": alignment.sentence_count_2,
    }


FEATURE_ORDER = [
    "span_similarity",
    "alignment_mean_forward",
    "alignment_mean_backward",
    "alignment_max",
    "coverage_forward",
    "coverage_backward",
    "lexical_jaccard",
    "length_ratio",
    "sentence_ratio",
    "sentence_count_1",
    "sentence_count_2",
]


def features_to_vector(feature_map: dict[str, float]) -> np.ndarray:
    return np.array([float(feature_map[name]) for name in FEATURE_ORDER], dtype=np.float32)


def load_sentence_transformer(model_ref: str, local_files_only: bool = True) -> SentenceTransformer:
    return SentenceTransformer(model_ref, local_files_only=local_files_only)


class AdaptivePlagiarismEngine:
    def __init__(self, config: dict[str, Any], base_dir: Path | None = None):
        self.base_dir = Path(base_dir or Path.cwd())
        self.config = config
        model_ref = self._resolve_model_reference(config)
        self.model = load_sentence_transformer(model_ref, local_files_only=bool(config.get("local_files_only", True)))
        self.threshold = float(config.get("threshold", 0.65))
        self.highlight_threshold = float(config.get("highlight_threshold", 0.35))
        self.sentence_limit = int(config.get("sentence_limit", 8))
        self.top_k_alignments = int(config.get("top_k_alignments", 8))
        self.classifier_bundle = self._load_classifier_bundle(config.get("classifier_path"))

    def _resolve_model_reference(self, config: dict[str, Any]) -> str:
        contrastive_dir = config.get("contrastive_model_dir")
        if contrastive_dir:
            resolved = self.base_dir / contrastive_dir
            if resolved.exists():
                return str(resolved)
        return str(config["model_name"])

    def _load_classifier_bundle(self, classifier_path: str | None) -> dict[str, Any] | None:
        if not classifier_path:
            return None
        resolved = self.base_dir / classifier_path
        if not resolved.exists():
            return None
        with resolved.open("rb") as handle:
            return pickle.load(handle)

    def predict(self, text1: str, text2: str) -> dict[str, Any]:
        representation = compute_pair_representation(
            model=self.model,
            text1=text1,
            text2=text2,
            sentence_limit=self.sentence_limit,
            highlight_threshold=self.highlight_threshold,
            top_k_alignments=self.top_k_alignments,
        )
        features = representation["features"]

        if self.classifier_bundle is not None:
            vector = features_to_vector(features).reshape(1, -1)
            scaler = self.classifier_bundle["scaler"]
            classifier = self.classifier_bundle["classifier"]
            probability = float(classifier.predict_proba(scaler.transform(vector))[0, 1])
            adaptive_threshold = float(self.classifier_bundle.get("threshold", 0.5))
            plagiarized = probability >= adaptive_threshold
            similarity = probability
            decision_source = "adaptive_classifier"
            response_threshold = adaptive_threshold
        else:
            similarity = float(features["alignment_mean_forward"])
            plagiarized = similarity >= self.threshold
            decision_source = "static_threshold"
            response_threshold = self.threshold

        return {
            "similarity": round(similarity, 4),
            "plagiarized": plagiarized,
            "threshold": round(response_threshold, 4),
            "decision_source": decision_source,
            "matched_sentences": representation["alignments"],
            "feature_summary": {key: round(float(value), 4) for key, value in features.items()},
        }
