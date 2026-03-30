import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer, util
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# =========================
# 🔹 Load Dataset
# =========================
df = pd.read_csv("pan_span_dataset_balanced.csv")

print("Dataset shape:", df.shape)
print("\nLabel distribution:\n", df['label'].value_counts())

# =========================
# 🔹 Train-Test Split
# =========================
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# =========================
# 🔥 Better SBERT Model
# =========================
model = SentenceTransformer('all-mpnet-base-v2')

# =========================
# 🔥 Better Sentence Splitter
# =========================
def split_sentences(text):
    sentences = re.split(r'[.!?]', str(text))
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences[:5]  # limit to first 5

# =========================
# 🔥 Improved Similarity Function
# =========================
def max_sentence_similarity(text1, text2):
    sents1 = split_sentences(text1)
    sents2 = split_sentences(text2)

    if not sents1 or not sents2:
        return 0

    emb1 = model.encode(sents1)
    emb2 = model.encode(sents2)

    sim_matrix = util.cos_sim(emb1, emb2)

    # 🔥 average of best matches (more stable than max)
    top_scores = sim_matrix.max(axis=1).values
    return top_scores.mean().item()

# =========================
# 🔹 Compute Similarities
# =========================
print("\nComputing similarities...")

train_sim = np.array([
    max_sentence_similarity(t1, t2)
    for t1, t2 in zip(train_df['text1'], train_df['text2'])
])

test_sim = np.array([
    max_sentence_similarity(t1, t2)
    for t1, t2 in zip(test_df['text1'], test_df['text2'])
])

# 🔥 Normalize to [0,1]
train_sim = (train_sim + 1) / 2
test_sim = (test_sim + 1) / 2

y_train = train_df['label'].values
y_test = test_df['label'].values

# =========================
# 🔍 Debug Similarity Stats
# =========================
print("\nSimilarity Stats:")
print("Min:", np.min(train_sim))
print("Max:", np.max(train_sim))
print("Mean:", np.mean(train_sim))

# =========================
# 🔥 Threshold Tuning
# =========================
print("\nFinding best threshold...")

best_acc = 0
best_threshold = 0

for t in np.arange(0.4, 0.8, 0.02):
    preds = (train_sim > t).astype(int)
    acc = accuracy_score(y_train, preds)

    print(f"Threshold {t:.2f} → Accuracy {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_threshold = t

print(f"\nBest threshold: {best_threshold:.2f}")

# =========================
# 🔥 Final Evaluation
# =========================
y_pred = (test_sim > best_threshold).astype(int)

print("\n📊 Final Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# 🔹 Save Predictions
# =========================
results_df = test_df.copy()
results_df["similarity"] = test_sim
results_df["prediction"] = y_pred

results_df.to_csv("model_predictions_advanced.csv", index=False)

print("\n📁 Predictions saved to model_predictions_advanced.csv")