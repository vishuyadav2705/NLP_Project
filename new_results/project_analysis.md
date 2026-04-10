# NLP Project Analysis

## 1. Project Snapshot

- **Project theme:** semantic plagiarism detection for paraphrased or rewritten text.
- **Current implementation status:** working **SBERT/MPNet similarity system**, not yet a contrastive-learning training framework.
- **Core repo outputs used for this analysis:** `pan_span_dataset_balanced.csv`, `model_predictions_advanced.csv`, `api.py`, `trainmodel.py`, `Data/preprocess.py`, and `frontend.py`.

This document is grounded in the actual codebase and generated artifacts. It therefore distinguishes between:

1. **What the survey proposes**
2. **What the current code really implements**

That distinction is important because the survey draft describes a future-looking span-level contrastive learning framework, while the repository currently implements a thresholded sentence-transformer plagiarism detector.

---

## 2. Survey View

### 2.1 What Has Been Done Over Time

#### Phase 1: Lexical overlap methods
- Classical plagiarism systems used **n-grams, TF-IDF, fingerprinting, and overlap scores**.
- These methods were efficient and easy to interpret.
- Their main weakness was poor performance on **paraphrased plagiarism**, where wording changes but meaning stays similar.

#### Phase 2: Word embedding methods
- Word2Vec and GloVe improved semantic awareness by mapping words into vector spaces.
- These methods helped with synonymy and partial semantic matching.
- However, they still struggled with **full sentence meaning**, reordering, and multi-sentence paraphrase structure.

#### Phase 3: Contextual transformer methods
- BERT introduced contextual embeddings that depend on sentence context.
- Sentence-BERT made similarity search practical by producing sentence-level embeddings and enabling efficient cosine similarity.
- This shifted plagiarism detection from surface matching to **semantic similarity estimation**.

#### Phase 4: System-oriented semantic plagiarism detectors
- Recent projects combine transformer embeddings, thresholding, and explainable highlights.
- They improve usability for review tasks, demos, and manual inspection.
- The current repository belongs to this stage.

### 2.2 Gap in Prior Work

The survey draft identifies four important gaps, and the codebase confirms that they are still valid research opportunities:

- **Lack of span-level supervision:** most practical systems compare full documents or a few split sentences instead of modeling annotated plagiarism spans end-to-end.
- **Weak negative sampling:** random negatives are easy to generate, but they do not force the model to learn difficult semantic distinctions.
- **Static decision boundaries:** a single threshold is simple, but it does not adapt to varying paraphrase difficulty.
- **Limited alignment modeling:** many systems compute similarity but do not explicitly learn structured alignment between matching spans.

### 2.3 Timeline

| Period | Typical method | Strength | Weakness |
| --- | --- | --- | --- |
| Early era | TF-IDF / n-grams / overlap | Fast, transparent | Weak on paraphrasing |
| Embedding era | Word2Vec / GloVe | Better lexical semantics | Weak sentence meaning |
| Transformer era | BERT / SBERT / sentence-transformers | Strong semantic similarity | Often threshold-driven and sentence-level |
| Proposed next step | Span-level contrastive learning | Fine-grained alignment and harder supervision | Not yet implemented in this repo |

---

## 3. Implementation View

### 3.1 What the Codebase Actually Does

The current system is a **semantic plagiarism detector** built from three major layers:

1. **Dataset construction**
   - `Data/preprocess.py` reads PAN XML annotations.
   - It extracts source and suspicious spans using offset and length metadata.
   - It creates positive samples from true plagiarism spans.
   - It creates negative samples by pairing the suspicious span with random chunks from unrelated source files.
   - It balances the final dataset by undersampling both labels.

2. **Similarity-based model evaluation**
   - `trainmodel.py` loads `pan_span_dataset_balanced.csv`.
   - It uses `SentenceTransformer('all-mpnet-base-v2')`.
   - For each text pair, it splits text into sentences.
   - It keeps only the first five non-trivial sentences.
   - It computes cosine similarity between sentence embeddings.
   - It uses the **average of the best sentence matches** as the pair score.
   - It scans thresholds from `0.40` to `0.78` to choose the best classification threshold.

3. **Deployment and explainability**
   - `api.py` exposes a FastAPI service.
   - The API returns:
     - normalized similarity
     - binary plagiarism verdict
     - threshold
     - matched sentence pairs
   - `frontend.py` provides a Streamlit review interface with score cards and sentence match display.

### 3.2 System Architecture

```mermaid
flowchart TD
    A[PAN XML + TXT corpus] --> B[Data/preprocess.py]
    B --> C[Span pair dataset]
    C --> D[Balanced CSV]
    D --> E[trainmodel.py]
    E --> F[SentenceTransformer all-mpnet-base-v2]
    F --> G[Sentence embeddings]
    G --> H[Cosine similarity matrix]
    H --> I[Best-match averaging]
    I --> J[Threshold tuning]
    J --> K[model_predictions_advanced.csv]
    K --> L[api.py]
    L --> M[frontend.py]
    M --> N[User-facing plagiarism review]
```

### 3.3 Data Preparation Pipeline

```mermaid
flowchart LR
    A[XML suspicious file] --> B[Extract plagiarism features]
    B --> C[Read source reference]
    C --> D[Slice source span]
    B --> E[Slice suspicious span]
    D --> F[Positive pair label=1]
    E --> F
    G[Random unrelated source chunk] --> H[Negative pair label=0]
    E --> H
    F --> I[Combined dataset]
    H --> I
    I --> J[Undersampling balance]
    J --> K[pan_span_dataset_balanced.csv]
```

### 3.4 Main Components

| Component | File | Role |
| --- | --- | --- |
| Data preprocessing | `Data/preprocess.py` | Builds span-level pair dataset from PAN annotations |
| Offline evaluation | `trainmodel.py` | Computes similarity, tunes threshold, exports predictions |
| API inference | `api.py` | Returns verdict and sentence-level evidence |
| Frontend | `frontend.py` | Streamlit UI for manual review |
| Runtime config | `model_config.json` | Stores model name and threshold |

### 3.5 Important Implementation Details

- The model used in deployment is **`all-mpnet-base-v2`**, not a custom-trained contrastive model.
- The API uses a **fixed threshold** loaded from `model_config.json` (`0.65`).
- Sentence highlighting uses an additional internal match threshold of **`0.6`** on raw cosine similarity before normalization.
- Both `trainmodel.py` and `api.py` limit sentence processing to the **first five filtered sentences**, which keeps inference light but may truncate evidence in long documents.
- Negative sampling is **random chunk based**, not hard-negative mining.

### 3.6 Implementation Limitations

The codebase is effective, but it does **not yet implement** the following survey proposal items:

- span-level contrastive loss training
- hard negative sampling
- adaptive thresholding
- explicit structural alignment learning

So the current system should be described as:

> A practical semantic plagiarism-detection pipeline using MPNet sentence embeddings, best-sentence matching, threshold-based classification, and explainable sentence highlights.

Not as:

> A fully implemented span-level contrastive learning system.

---

## 4. Innovation Aspect

### 4.1 Honest Innovation Claim

The strongest innovation in the current repository is **system-level integration**, not invention of a new foundation model.

What is genuinely distinctive here:

- **Span-oriented PAN preprocessing:** the repo builds a plagiarism dataset directly from PAN annotation offsets instead of only using generic sentence-pair datasets.
- **Best-match sentence aggregation:** instead of one document-level cosine score, the system compares sentence embeddings and averages the strongest sentence alignments.
- **Threshold tuning on project data:** the model selects a threshold empirically using its own balanced dataset.
- **Explainable output:** the API and UI return matched sentence pairs for human inspection.
- **End-to-end delivery:** preprocessing, model scoring, API serving, and frontend review are all present in one repo.

### 4.2 Proposed Innovation vs Current Innovation

| Category | Survey proposal | Current repo status |
| --- | --- | --- |
| Training objective | Contrastive learning | Not implemented |
| Negative mining | Hard negatives | Not implemented |
| Granularity | Span-level learning | Partially present in preprocessing, not in learned objective |
| Decision rule | Adaptive learned boundary | Not implemented |
| Explainability | Fine-grained semantic matching | Implemented through sentence highlights |
| Deployability | Practical review system | Implemented |

### 4.3 Best Positioning for the Project

The most defensible framing is:

> This project contributes a practical semantic plagiarism-detection system that operationalizes PAN span extraction, MPNet-based sentence matching, tuned threshold classification, and interpretable sentence-level evidence in a deployable API/UI workflow.

If the project is extended with actual contrastive training and hard negatives, then the stronger research claim in the survey would become accurate.

---

## 5. Quantitative Analysis

### 5.1 Dataset Summary

Using `pan_span_dataset_balanced.csv`:

- Total rows: **20,176**
- Label 0 rows: **10,088**
- Label 1 rows: **10,088**

Text size statistics:

| Field | Mean chars | Median chars | 95th percentile chars | Mean sentence count | Median sentence count |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text1` | 3719.02 | 212 | 21466 | 34.85 | 4 |
| `text2` | 3633.34 | 692 | 19394 | 37.74 | 8 |

Interpretation:

- The dataset has a **very long tail** in span length.
- Median lengths are much smaller than means, which means some extracted spans are extremely large.
- This helps explain why the implementation clips inference to the first few sentences.

### 5.2 Model Output Summary

Using `model_predictions_advanced.csv`:

- Evaluated rows: **4,036**
- Accuracy: **0.9058**
- Precision: **0.9170**
- Recall: **0.8966**
- F1 score: **0.9067**

Confusion matrix:

| Actual \\ Predicted | 0 | 1 |
| --- | ---: | ---: |
| 0 | 1810 | 167 |
| 1 | 213 | 1846 |

Interpretation:

- The model is well balanced across precision and recall.
- False positives are slightly fewer than false negatives.
- The performance is strong for a threshold-based semantic similarity pipeline without custom training.

### 5.3 Similarity Behavior

Average similarity by class:

| Label | Mean similarity | Median similarity | 10th percentile | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.5988 | 0.5965 | 0.5460 | 0.6560 |
| 1 | 0.7971 | 0.7930 | 0.6574 | 0.9392 |

Interpretation:

- Positive and negative distributions are separated, but they overlap around the `0.65` to `0.67` range.
- That overlap zone is where most decision errors are expected.

### 5.4 Threshold Analysis

Threshold scanning from `0.40` to `0.78` shows:

- Accuracy peaks near **0.66**
- The configured deployment threshold is **0.65**
- Recall decreases steadily as threshold increases
- Precision becomes very high above `0.68`, but with stronger loss in recall

This means the current operating point is sensible for a balanced trade-off.

---

## 6. Figures

### 6.1 Dataset Label Distribution

![Dataset label distribution](./dataset_label_distribution.png)

### 6.2 Span Length Distribution

![Span length distribution](./span_length_distribution.png)

### 6.3 Similarity Score Distribution by Class

![Similarity distribution](./similarity_distribution.png)

### 6.4 Threshold Sweep

![Threshold sweep](./threshold_sweep.png)

### 6.5 Confusion Matrix

![Confusion matrix](./confusion_matrix.png)

---

## 7. Key Findings

1. The repository already implements a **strong applied semantic plagiarism detector**.
2. The repo’s actual method is **simpler than the survey proposal** and should be described honestly.
3. The strongest current contribution is **end-to-end system design**, not a novel contrastive model.
4. The dataset contains a **long span-length tail**, which affects inference design choices.
5. The prediction output shows **solid performance** with about **90.6% accuracy** and **90.7% F1**.
6. The best empirical threshold is close to the deployed threshold, which supports the current configuration.

---

## 8. Recommended Next Steps

To align the implementation with the survey proposal, the next engineering steps would be:

1. Replace threshold-only training with a **contrastive objective** over PAN span pairs.
2. Add **hard negative mining** instead of random chunk negatives.
3. Remove or relax the **first-five-sentences** cap during offline experiments.
4. Compare current MPNet baseline against:
   - MiniLM
   - DistilBERT
   - a custom contrastive fine-tuned sentence transformer
5. Add a formal experiment table with:
   - accuracy
   - precision
   - recall
   - F1
   - threshold sensitivity

---

## 9. Output Files in `new_results`

- `project_analysis.md`
- `generate_analysis.py`
- `metrics.json`
- `threshold_sweep.csv`
- `false_positives.csv`
- `false_negatives.csv`
- `dataset_label_distribution.png`
- `span_length_distribution.png`
- `similarity_distribution.png`
- `threshold_sweep.png`
- `confusion_matrix.png`
