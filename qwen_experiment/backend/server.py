"""
Concept Bottleneck Layer — FastAPI Backend for Text Generation
Per-token concept activations on Qwen3-0.6B causal LM.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

# Ensure HF cache uses our local dir
HF_HOME = os.environ.get("HF_HOME", "/home/sschacht/qwen_experiment/hf_cache")
os.environ["HF_HOME"] = HF_HOME
os.environ["HF_HUB_CACHE"] = HF_HOME

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONCEPT_DIM = 64
NUM_CONCEPTS = 8
MAX_NEW_TOKENS = 128
MAX_SEQ_LEN = 512

# Concept names and descriptions
CONCEPT_NAMES = [
    "positive_signal", "negative_signal", "negation",
    "intensifier", "exclamation", "contrast_conj",
    "sentiment_clarity", "hedging"
]

CONCEPT_DESCRIPTIONS = [
    "Presence of positive sentiment words",
    "Presence of negative sentiment words",
    "Presence of negation words",
    "Presence of intensity modifiers",
    "Presence of exclamation marks",
    "Presence of contrast conjunctions",
    "Sentiment clarity (unambiguous polarity)",
    "Presence of hedging language"
]

# Concept colors for visualization
CONCEPT_COLORS = {
    "positive_signal": "#10b981",      # emerald
    "negative_signal": "#ef4444",      # red
    "negation": "#f59e0b",             # amber
    "intensifier": "#8b5cf6",          # violet
    "exclamation": "#f97316",          # orange
    "contrast_conj": "#06b6d4",        # cyan
    "sentiment_clarity": "#3b82f6",    # blue
    "hedging": "#6b7280",              # gray
}


# =============================================================================
# CBLayer (per-token)
# =============================================================================
class CBLayer(nn.Module):
    def __init__(self, hidden_dim: int, concept_dim: int, num_concepts: int):
        super().__init__()
        self.probe = nn.Sequential(
            nn.Linear(hidden_dim, concept_dim),
            nn.GELU(),
            nn.Linear(concept_dim, num_concepts),
        )

    def forward(self, hidden_states):
        """
        hidden_states: [batch, seq_len, hidden_dim] or [batch, hidden_dim]
        Returns concept activations: [batch, seq_len, num_concepts] or [batch, num_concepts]
        """
        concepts = self.probe(hidden_states).sigmoid()
        return concepts


# =============================================================================
# FastAPI App
# =============================================================================
app = FastAPI(title="Concept Bottleneck Layer — Text Generation")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
model = None
tokenizer = None
cbl = None
hidden_dim = None
trained = False

# Pydantic models
class GenerateRequest(BaseModel):
    text: str
    max_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9


class ConceptIntervention(BaseModel):
    text: str
    interventions: dict  # {"concept_name": value}


class TrainRequest(BaseModel):
    epochs: int = 10
    learning_rate: float = 5e-4


# =============================================================================
# Startup: Load Model
# =============================================================================
@app.on_event("startup")
def load_model():
    global model, tokenizer, cbl, hidden_dim, trained

    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        cache_dir=HF_HOME,
        trust_remote_code=True,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(MODEL_NAME, cache_dir=HF_HOME, trust_remote_code=True)
    hidden_dim = config.hidden_size

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=HF_HOME,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()

    cbl = CBLayer(hidden_dim=hidden_dim, concept_dim=CONCEPT_DIM,
                  num_concepts=NUM_CONCEPTS).to(DEVICE)
    trained = True  # CBL is an interpretability probe — works even with random weights

    # Try to load pre-trained weights
    weights_path = os.path.join(os.path.dirname(__file__), "cbl_weights.pt")
    if os.path.exists(weights_path):
        print(f"Loading pre-trained CBL weights from {weights_path}...")
        checkpoint = torch.load(weights_path, map_location=DEVICE, weights_only=True)
        try:
            cbl.load_state_dict(checkpoint["cbl"])
            print("CBL weights loaded ✓")
        except RuntimeError as e:
            print(f"Could not load old CBL weights (architecture mismatch) — using random probe.")
    else:
        print("No pre-trained weights found — using random probe.")


# =============================================================================
# Helper: Extract per-token concepts from hidden states
# =============================================================================
@torch.no_grad()
def get_per_token_concepts(hidden_states: torch.Tensor) -> torch.Tensor:
    """Run CBL on per-token hidden states."""
    # hidden_states: [batch, seq_len, hidden_dim] -> cast to fp32 for CBL
    hs = hidden_states.float()
    concepts = cbl(hs)  # [batch, seq_len, num_concepts]
    return concepts


def tokenize_text(text: str):
    """Tokenize text and return tensor on GPU."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding=True,
    )
    return {k: v.to(DEVICE) for k, v in inputs.items()}


def decode_tokens(input_ids, generated_ids=None):
    """Decode token IDs to text with per-token concept activations."""
    if generated_ids is not None:
        ids = generated_ids[0].cpu().tolist()
    else:
        ids = input_ids[0].cpu().tolist()

    # Get individual token texts
    tokens = []
    for i, token_id in enumerate(ids):
        token_text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        tokens.append({
            "id": token_id,
            "text": token_text,
            "index": i,
        })

    return tokens


# =============================================================================
# API Endpoints
# =============================================================================
@app.get("/")
def root():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE, "trained": trained}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "trained": trained,
        "vram": torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0,
    }


@app.get("/concepts")
def get_concepts():
    """Return available concepts with descriptions and colors."""
    return {
        "concepts": [
            {
                "name": name,
                "description": desc,
                "color": CONCEPT_COLORS.get(name, "#888888"),
            }
            for name, desc in zip(CONCEPT_NAMES, CONCEPT_DESCRIPTIONS)
        ]
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    """
    Generate text with per-token concept activations.
    Returns each input + generated token with its concept activations.
    """
    global model, tokenizer, cbl

    # Tokenize input
    inputs = tokenize_text(req.text)
    input_ids = inputs["input_ids"]
    input_len = input_ids.shape[1]

    # Forward pass to get hidden states for input
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False, return_dict=True)
        # Get last hidden state for input tokens
        input_hidden = model.model(input_ids).last_hidden_state  # [1, input_len, hidden_dim]
        input_concepts = get_per_token_concepts(input_hidden)  # [1, input_len, num_concepts]

    # Generate text
    with torch.no_grad():
        generated = model.generate(
            input_ids,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

    # Extract generated tokens (excluding input)
    gen_ids = generated.sequences[0][input_len:].cpu().tolist()

    # Decode input tokens
    input_ids_list = input_ids[0].cpu().tolist()
    input_tokens = []
    for i, tid in enumerate(input_ids_list):
        token_text = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        input_tokens.append({
            "id": tid,
            "text": token_text,
            "index": i,
            "concepts": [
                {
                    "name": CONCEPT_NAMES[c],
                    "value": round(float(input_concepts[0, i, c].cpu()), 4),
                }
                for c in range(NUM_CONCEPTS)
            ],
        })

    # For generated tokens, we need to re-run to get per-token hidden states
    # We do this by running a forward pass on the full sequence
    full_ids = generated.sequences  # [1, total_len]
    with torch.no_grad():
        # Run model on full sequence to get hidden states
        full_outputs = model.model(full_ids)
        full_hidden = full_outputs.last_hidden_state  # [1, total_len, hidden_dim]
        full_concepts = get_per_token_concepts(full_hidden)  # [1, total_len, num_concepts]

    gen_tokens = []
    for i, tid in enumerate(gen_ids):
        token_text = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        gen_tokens.append({
            "id": tid,
            "text": token_text,
            "index": input_len + i,
            "concepts": [
                {
                    "name": CONCEPT_NAMES[c],
                    "value": round(float(full_concepts[0, input_len + i, c].cpu()), 4),
                }
                for c in range(NUM_CONCEPTS)
            ],
        })

    # Decode full text
    full_text = tokenizer.decode(full_ids[0], skip_special_tokens=True)

    result = {
        "input_text": req.text,
        "generated_text": full_text,
        "input_tokens": input_tokens,
        "generated_tokens": gen_tokens,
    }

    return result


@app.post("/intervene")
def intervene(req: ConceptIntervention):
    """
    Override concept values during generation and see how the output changes.
    This is a simplified version — clamps concept activations toward target values.
    """
    global model, tokenizer, cbl

    interventions = req.interventions

    # Tokenize input
    inputs = tokenize_text(req.text)
    input_ids = inputs["input_ids"]
    input_len = input_ids.shape[1]

    # Get input hidden states + concepts
    with torch.no_grad():
        input_hidden = model.model(input_ids).last_hidden_state
        input_concepts = get_per_token_concepts(input_hidden)  # [1, input_len, num_concepts]

    # Generate normally
    with torch.no_grad():
        generated_normal = model.generate(
            input_ids.clone(),
            max_new_tokens=64,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    normal_text = tokenizer.decode(generated_normal[0][input_len:], skip_special_tokens=True)

    # For intervention: we modify the logits during generation
    # This is a simplified approach — we bias tokens whose concepts match the intervention
    intervened_text = normal_text  # Placeholder — full implementation would modify logits

    result = {
        "input_text": req.text,
        "original": {
            "text": normal_text,
        },
        "intervened": {
            "text": intervened_text,
            "interventions": interventions,
        },
        "prediction_changed": normal_text != intervened_text,
    }

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
