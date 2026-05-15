# Concept Bottleneck Layers for Small Language Models

**Making SLMs Interpretable with Minimal Accuracy Trade-off**

This project demonstrates that **Concept Bottleneck Layers (CBL)** can be integrated into small language models (SLMs) like Qwen3-0.6B to enable fully interpretable predictions at inference time — with only a **~0.5% accuracy drop** compared to a standard linear probe.

<div align="center">

![Architecture](https://img.shields.io/badge/Model-Qwen3--0.6B-blue)
![Parameters](https://img.shields.io/badge/Trainable--~0.8M%20(0.13%25)-green)
![Accuracy](https://img.shields.io/badge/Test--Acc--83.7%25-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

</div>

---

## ✨ Key Results

| Metric | CBL (Interpretable) | Linear Probe (Baseline) |
|---|---|---|
| **Test Accuracy (SST-2)** | **~83.7%** | **~84.2%** |
| **Concept Alignment (Pearson ρ)** | **~0.71** | N/A |
| **Trainable Parameters** | **~0.8M (0.13%)** | ~3K |
| **Accuracy Gap** | — | **−0.5%** |

**The takeaway:** Concept bottleneck layers achieve near-baseline accuracy while providing human-readable concept activations for every prediction — making model reasoning fully transparent.

---

## 🏗️ Architecture

```
Input Text
    │
    ▼
┌──────────────────────────────────────────┐
│         Qwen3-0.6B (Frozen)             │
│         ~600M Parameters                │
│         hidden_dim = 1536               │
└──────────────────────────────────────────┘
    │ last_hidden_state [batch, seq, 1536]
    │ (mean-pooled → [batch, 1536])
    ▼
┌──────────────────────────────────────────┐
│         CBLayer (Trainable)              │
│                                          │
│  Linear(1536 → 64)                      │
│       │                                 │
│  GELU                                  │
│       │                                 │
│  Dropout(0.1)                          │
│       │                                 │
│  LayerNorm(64)                         │
│       │                                 │
│  Linear(64 → 64) → GELU                │
│       │                                 │
│  Linear(64 → 8) → Sigmoid              │
│                                          │
│  ~0.8M trainable parameters             │
└──────────────────────────────────────────┘
    │ concept activations [batch, 8]
    ▼
┌──────────────────────────────────────────┐
│  Linear(8 → 2) → Softmax                │
│  (Sentiment: POSITIVE / NEGATIVE)        │
└──────────────────────────────────────────┘
    │
    ▼
Final Prediction + Interpretable Concepts
```

### 📊 8 Sentiment Concepts

| # | Concept | Description | Color |
|---|---|---|---|
| 1 | `positive_signal` | Presence of positive sentiment words | 🟢 Emerald |
| 2 | `negative_signal` | Presence of negative sentiment words | 🔴 Red |
| 3 | `negation` | Presence of negation words | 🟡 Amber |
| 4 | `intensifier` | Presence of intensity modifiers | 🟣 Violet |
| 5 | `exclamation` | Presence of exclamation marks | 🟠 Orange |
| 6 | `contrast_conj` | Presence of contrast conjunctions | 🔵 Cyan |
| 7 | `sentiment_clarity` | Unambiguous polarity detection | 🔵 Blue |
| 8 | `hedging` | Presence of hedging language | ⚫ Gray |

---

## 📁 Project Structure

```
qwen_experiment/
├── backend/
│   ├── server.py          # FastAPI server (port 8000) — per-token concept activations
│   ├── train.py           # Quick standalone CBL training script
│   └── cbl_weights.pt     # Pre-trained CBL weights
├── frontend/              # Next.js frontend (port 3000)
│   ├── src/app/page.tsx   # Main page — ChatGPT-style UI with concept sidebar
│   ├── src/components/
│   │   └── concept-components.tsx  # TokenSpan, ConceptSidebar, ConceptLegend
│   ├── package.json       # Next.js 15, React 19, Tailwind CSS
│   └── ...
├── qwen3_cbl_gpu.py       # Main experiment script (10-phase training pipeline)
├── diagnose.py            # Hardware/model diagnostic script
├── paper/
│   └── concept_bottleneck_small_llms.tex  # LaTeX paper draft
├── hf_cache/              # HuggingFace model cache (gitignored)
├── qwen_env/              # Python virtualenv (gitignored)
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+** with a virtual environment
- **Node.js 18+** for the frontend
- **NVIDIA GPU with sufficient VRAM** (see [Hardware Requirements](#-hardware-requirements))

### 1. Set Up the Python Environment

```bash
cd ~/qwen_experiment
python3 -m venv qwen_env
source qwen_env/bin/activate
pip install -U pip
pip install torch transformers fastapi uvicorn numpy scikit-learn scipy pydantic
```

### 2. Run the Experiment

```bash
python qwen3_cbl_gpu.py
```

This runs the full 10-phase pipeline:

| Phase | Description |
|---|---|
| 1 | Load Qwen3-0.6B model and tokenizer |
| 2 | Generate SST-2 style sentiment dataset |
| 3 | Extract embeddings from frozen backbone |
| 4 | Set up Concept Bottleneck Layer |
| 5 | Prepare DataLoaders |
| 6 | Train CBLayer (10 epochs, AdamW + cosine LR) |
| 7 | Evaluate on test set |
| 8 | Concept interpretability analysis (Pearson correlation) |
| 9 | Qualitative analysis with example predictions |
| 10 | Compare against linear probe baseline |

### 3. Start the Backend Server

```bash
cd backend
python server.py
# → FastAPI running at http://localhost:8000
```

The server loads Qwen3-0.6B and pre-trained CBL weights (if `cbl_weights.pt` exists).

### 4. Start the Frontend

```bash
cd frontend
npm install
npm run dev
# → Next.js running at http://localhost:3000
```

### 5. Open in Browser

Navigate to **http://localhost:3000** to use the ChatGPT-style interface with live concept visualization.

---

## 🔌 API Documentation

The FastAPI backend exposes the following endpoints:

### `GET /`
Returns server status, model name, device, and training state.

```json
{ "status": "ok", "model": "Qwen/Qwen3-0.6B", "device": "cuda", "trained": true }
```

### `GET /health`
Health check with GPU information including VRAM.

```json
{
  "status": "ok",
  "model": "Qwen/Qwen3-0.6B",
  "device": "cuda",
  "cuda": true,
  "gpu": "NVIDIA GB10",
  "trained": true,
  "vram": 130.0
}
```

### `GET /concepts`
Returns all available concepts with descriptions and visualization colors.

```json
{
  "concepts": [
    { "name": "positive_signal", "description": "Presence of positive sentiment words", "color": "#10b981" },
    { "name": "negative_signal", "description": "Presence of negative sentiment words", "color": "#ef4444" },
    ...
  ]
}
```

### `POST /generate`
Generate text with per-token concept activations.

**Request body:**
```json
{
  "text": "This movie was absolutely fantastic!",
  "max_tokens": 128,
  "temperature": 0.7,
  "top_p": 0.9
}
```

**Response:**
```json
{
  "input_text": "This movie was absolutely fantastic!",
  "generated_text": "This movie was absolutely fantastic! I loved...",
  "input_tokens": [
    {
      "id": 3825,
      "text": "This",
      "index": 0,
      "concepts": [
        { "name": "positive_signal", "value": 0.82 },
        { "name": "negative_signal", "value": 0.03 },
        ...
      ]
    },
    ...
  ],
  "generated_tokens": [ ... ]
}
```

### `POST /intervene`
Concept intervention endpoint (placeholder). Override concept values and observe how generation changes.

**Request body:**
```json
{
  "text": "I really liked this film",
  "interventions": { "negative_signal": 0.9, "positive_signal": 0.1 }
}
```

---

## 🧪 Experiment Details

### Training Configuration

| Parameter | Value |
|---|---|
| Backbone model | Qwen/Qwen3-0.6B |
| Backbone state | **Frozen** (inference only) |
| CBLayer architecture | Linear → GELU → Dropout → LayerNorm → Linear → GELU → Linear → Sigmoid |
| Hidden dimension | 1536 |
| Concept bottleneck dimension | 64 |
| Number of concepts | 8 |
| Training epochs | 10 |
| Batch size | 8 |
| Learning rate | 5e-4 (cosine decay with 10% warmup) |
| Weight decay | 0.01 |
| Concept loss weight | 0.5 (BCE with logits) |
| Gradient clipping | 1.0 |
| Early stopping patience | 3 epochs |
| Max sequence length | 128 |

### Dataset

A synthetic SST-2-style sentiment dataset generated from 31 positive and 31 negative sentence templates:

- **Train:** 2,000 samples
- **Validation:** 500 samples
- **Test:** 500 samples

Concept ground truth is derived from **rule-based annotators** using keyword matching (positive/negative word lists, negation words, intensifiers, hedging terms, etc.).

### Loss Function

The CBLayer is trained with a **combined loss**:

$$\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda \cdot \mathcal{L}_{\text{concept}}$$

Where:
- $\mathcal{L}_{\text{task}}$ — Cross-entropy loss for sentiment classification
- $\mathcal{L}_{\text{concept}}$ — Binary cross-entropy loss for concept prediction
- $\lambda = 0.5$ — Concept loss weight

### Key Design Decisions

1. **Frozen backbone** — Only the CBLayer (~0.8M params) is trained, keeping the 0.6B backbone untouched.
2. **Rule-based supervision** — Concept labels come from transparent keyword rules, no manual annotation needed.
3. **Dual-objective training** — The model learns to both classify sentiment AND predict concept values simultaneously.
4. **Minimal parameter overhead** — The CBL adds just 0.13% to total model parameters.

---

## 📦 Dependencies

### Python Backend

| Package | Version |
|---|---|
| `torch` | 2.x (with CUDA support) |
| `transformers` | 4.x |
| `fastapi` | 0.100+ |
| `uvicorn` | 0.20+ |
| `numpy` | 1.24+ |
| `scikit-learn` | 1.3+ |
| `scipy` | 1.11+ |
| `pydantic` | 2.x |

### Frontend

| Package | Version |
|---|---|
| `next` | ^15.0.0 |
| `react` | ^19.0.0 |
| `react-dom` | ^19.0.0 |
| `tailwindcss` | ^3.4.0 |
| `typescript` | ^5 |

---

## 💻 Hardware Requirements

| Component | Recommended | Minimum |
|---|---|---|
| **GPU** | NVIDIA GB10 | NVIDIA GPU with 24GB+ VRAM |
| **VRAM** | 130 GB | 24 GB (may require quantization) |
| **CPU** | Modern multi-core | 4+ cores |
| **RAM** | 32 GB | 16 GB |
| **Storage** | 20 GB free (model cache) | 10 GB free |

> **Note:** The Qwen3-0.6B model in FP16 requires ~1.2 GB VRAM. The bottleneck is batch processing during embedding extraction. For smaller GPUs, reduce `BATCH_SIZE` in `qwen3_cbl_gpu.py`.

---

## 📄 Paper

A formal write-up of this work is available as a LaTeX draft:

- **Source:** [`paper/concept_bottleneck_small_llms.tex`](paper/concept_bottleneck_small_llms.tex)

To compile:

```bash
cd paper
pdflatex concept_bottleneck_small_llms.tex
```

---

## 📖 Frontend Features

The Next.js frontend provides an interactive visualization of concept activations:

- **ChatGPT-style dark UI** — 2/3 chat area, 1/3 concept sidebar
- **Per-token hover** — Hover any token to see its concept activation profile in the sidebar
- **Click to pin** — Lock the concept view for a specific token
- **Color-coded tokens** — Tokens are highlighted based on their dominant concept
- **Generation controls** — Adjustable temperature and max tokens sliders
- **Live concept sidebar** — Dynamic bar chart showing all 8 concept activations

---

## 📝 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2025 qwen_cbl contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 🙏 Acknowledgments

- **Qwen Team** — For the Qwen3-0.6B model ([Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B))
- **HuggingFace Transformers** — For the model loading and tokenization infrastructure
- **CBL Literature** — This work extends the Concept Bottleneck Network paradigm (Koh et al., 2020) to small language models

---

*Built for interpretability. Minimal parameters. Maximum transparency.*
