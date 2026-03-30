from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
import numpy as np
import json
import re

# =========================
# Load model config
# =========================
with open("model_config.json") as f:
    config = json.load(f)

model = SentenceTransformer(config["model_name"])
threshold = config["threshold"]

# =========================
# FastAPI app
# =========================
app = FastAPI(title="Plagiarism Detection API")

# =========================
# Input schema
# =========================
class TextInput(BaseModel):
    text1: str
    text2: str

# =========================
# Sentence splitting
# =========================
def split_sentences(text):
    sentences = re.split(r'[.!?]', str(text))
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences[:5]

# =========================
# Similarity function
# =========================
def compute_similarity(text1, text2):
    sents1 = split_sentences(text1)
    sents2 = split_sentences(text2)

    if not sents1 or not sents2:
        return 0.0

    emb1 = model.encode(sents1)
    emb2 = model.encode(sents2)

    sim_matrix = util.cos_sim(emb1, emb2)

    # average best matches
    top_scores = sim_matrix.max(axis=1).values
    score = top_scores.mean().item()

    # normalize
    return (score + 1) / 2

# =========================
# API endpoint
# =========================
@app.post("/predict")
def predict(input: TextInput):
    similarity = compute_similarity(input.text1, input.text2)

    return {
        "similarity": round(similarity, 4),
        "plagiarized": similarity > threshold
    }

# =========================
# Root endpoint
# =========================
@app.get("/")
def home():
    return {"message": "Plagiarism Detection API is running 🚀"}