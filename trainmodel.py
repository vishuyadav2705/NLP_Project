import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 🔹 Load dataset
df = pd.read_csv("pan_dataset_balanced.csv")

print("Dataset shape:", df.shape)

# 🔹 Load SBERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 🔹 Convert text → embeddings
print("\nGenerating embeddings...")

embeddings_1 = model.encode(df['text1'].tolist(), show_progress_bar=True)
embeddings_2 = model.encode(df['text2'].tolist(), show_progress_bar=True)

# 🔹 Combine embeddings (difference + element-wise multiply)
X = np.concatenate([
    np.abs(embeddings_1 - embeddings_2),
    embeddings_1 * embeddings_2
], axis=1)

y = df['label'].values

# 🔹 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔹 Train classifier
print("\nTraining model...")

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# 🔹 Predictions
y_pred = clf.predict(X_test)

# 🔹 Evaluation
print("\nEvaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))