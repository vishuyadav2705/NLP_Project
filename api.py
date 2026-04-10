import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from plagiarism_core import AdaptivePlagiarismEngine

# =========================
# Load model config safely
# =========================
try:
    with open("model_config.json") as f:
        config = json.load(f)
except FileNotFoundError:
    raise RuntimeError("model_config.json not found. Please create it.")

engine = AdaptivePlagiarismEngine(config=config, base_dir=Path(__file__).resolve().parent)
threshold = float(config["threshold"])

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
# API endpoint
# =========================
@app.post("/predict")
def predict(input: TextInput):
    try:
        return engine.predict(input.text1, input.text2)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# Health check
# =========================
@app.get("/")
def home():
    contrastive_path = Path(__file__).resolve().parent / config.get("contrastive_model_dir", "")
    return {
        "message": "Plagiarism Detection API is running 🚀",
        "model": config["model_name"],
        "threshold": threshold,
        "decision_mode": "adaptive_classifier" if engine.classifier_bundle else "static_threshold",
        "contrastive_model_available": contrastive_path.exists(),
    }

@app.get("/health")
def health():
    return {"status": "OK"}
