#  Sentiment Analysis using LLM (Reliability & Reasoning Prompts)

This project performs multilingual sentiment analysis (Arabic/English) using an LLM via OpenRouter + LangChain.

It supports **two main prompt strategies**:
- **reliable**: strict JSON output, no reasoning, safe fallback on uncertainty
- **reasoned**: strict JSON output + a short, sanitized reasoning summary (no chain-of-thought)

A third mode exists:
- **reasonable**: faster/clean JSON without reasoning

## Output Schema (JSON)
The model returns a single JSON object with:
- sentiment: positive | negative | neutral | mixed
- confidence: 0.0 - 1.0
- intensity: 0 - 5
- aspects: up to 5 aspects with evidence phrases from input
- explanation: 1-2 short grounded sentences
- reasoning: null (reliable/reasonable) OR short justification (reasoned)
- flags: { sarcasm_possible, toxicity, language }
- summary: short neutral summary

## Setup

### 1) Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate     # Linux/Mac
# .venv\Scripts\activate      # Windows
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```
### 3) Configure environment variables

Copy .env.example to .env and add your key:
```bash
cp .env.example .env
```
Set:

OPENROUTER_API_KEY=...

Usage
Option A: Call service directly

Example (create a small runner script or use Python REPL):
```bash
from sentiment.service import analyze

text = "Amazing camera, but the battery dies fast."
print(analyze(text, mode="reliable"))
print(analyze(text, mode="reasoned"))
```

### 4) Run the app
Option B: If you have app_sentiment.py

Run:
```bash
python -m sentiment.app_sentiment

```

Notes

The system prompt enforces: JSON only, no markdown.
Evidence phrases must be near-verbatim from the input.
In reliable mode, if the model cannot comply, it returns a safe neutral JSON with confidence 0.0.