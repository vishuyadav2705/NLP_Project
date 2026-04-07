from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, util
import numpy as np
import json
import re

# =========================
# Load model config safely
# =========================
try:
    with open("model_config.json") as f:
        config = json.load(f)
except FileNotFoundError:
    raise RuntimeError("model_config.json not found. Please create it.")

model = SentenceTransformer(config["model_name"])
threshold = config["threshold"]

# =========================
# FastAPI app
# =========================
app = FastAPI(
    title="AI Plagiarism Detection API",
    description="Detects paraphrase plagiarism using Sentence-BERT",
    version="1.0"
)

# =========================
# Input schema (with validation)
# =========================
class TextInput(BaseModel):
    text1: str = Field(..., min_length=5, description="Original text")
    text2: str = Field(..., min_length=5, description="Suspected text")

# =========================
# Sentence splitting
# =========================
def split_sentences(text):
    sentences = re.split(r'[.!?]', str(text))
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences[:5]

# =========================
# Similarity + Highlight
# =========================
def compute_similarity_and_highlight(text1, text2):
    sents1 = split_sentences(text1)
    sents2 = split_sentences(text2)

    if not sents1 or not sents2:
        return 0.0, []

    emb1 = model.encode(sents1)
    emb2 = model.encode(sents2)

    sim_matrix = util.cos_sim(emb1, emb2)

    # 🔥 find best matches
    highlights = []
    for i, row in enumerate(sim_matrix):
        best_idx = int(np.argmax(row))
        score = row[best_idx].item()

        if score > 0.6:  # highlight threshold
            highlights.append({
                "text1_sentence": sents1[i],
                "text2_sentence": sents2[best_idx],
                "similarity": round((score + 1) / 2, 3)
            })

    # overall similarity
    top_scores = sim_matrix.max(axis=1).values
    score = top_scores.mean().item()

    return (score + 1) / 2, highlights

# =========================
# API endpoint
# =========================
@app.post("/predict")
def predict(input: TextInput):
    try:
        similarity, highlights = compute_similarity_and_highlight(
            input.text1, input.text2
        )

        return {
            "similarity": round(similarity, 4),
            "plagiarized": similarity > threshold,
            "threshold": threshold,
            "matched_sentences": highlights
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Health check
# =========================
@app.get("/")
def home():
    return {
        "message": "Plagiarism Detection API is running 🚀",
        "model": config["model_name"],
        "threshold": threshold
    }

@app.get("/health")
def health():
    return {"status": "OK"}