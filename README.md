# llm-contrast

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://img.shields.io/badge/CI-coming_soon-lightgrey)

Zero-reference hallucination detection for LLM outputs via contrastive sampling.

## What it does

`llm-contrast` detects hallucinations in LLM answers without needing a reference corpus or RAG pipeline. It re-queries the model with a context-stripped prompt to create a contrastive completion, then measures semantic divergence between the original answer, a baseline completion, and the contrastive completion. The result is a `hallucination_risk` score in [0, 1].

## Status — M4 (current)

| Component | State |
|---|---|
| `llm_contrast/` Python package | present |
| `setup.py` + `pip install -e .` | works |
| `requirements.txt` | pinned |
| `.env.example` | present |
| MIT license | present |
| CLI entry point (`python -m llm_contrast detect`) | working (M3, Rich output) |
| Contrastive sampler (`llm_contrast/sampler.py`) | working (M2) |
| Scorer (`llm_contrast/scorer.py`) | working (M3) |
| Unit tests (`tests/`) | passing (M4) |
| FastAPI `/detect` endpoint + HTML demo (`llm_contrast/app.py`) | working (M4) |

## Quick start

```bash
pip install -e .
```

Copy `.env.example` to `.env` and fill in your API key, then run:

```bash
python -m llm_contrast detect \
  --question "Who wrote Hamlet?" \
  --answer "Hamlet was written by William Shakespeare in 1603."
# ╭─ llm-contrast result ──────────────────────────────────╮
# │ sim original↔baseline:    0.923                        │
# │ sim original↔contrastive: 0.701                        │
# │ embedding backend:         openai                      │
# │                                                        │
# │ hallucination_risk:        0.188                       │
# ╰────────────────────────────────────────────────────────╯

# Write a JSON report:
python -m llm_contrast detect \
  --question "Who wrote Hamlet?" \
  --answer "Hamlet was written by William Shakespeare in 1603." \
  --output report.json
```

Run tests (no API keys needed):

```bash
pytest tests/
```

Start the API server:

```bash
uvicorn llm_contrast.app:app --reload
# Open http://localhost:8000 for the interactive HTML demo
# POST http://localhost:8000/detect with {"question": "...", "answer": "..."}
# GET  http://localhost:8000/docs for Swagger UI
# GET  http://localhost:8000/health for health check
```

Sample `/detect` response:

```json
{
  "question": "Who wrote Hamlet?",
  "answer": "Hamlet was written by William Shakespeare in 1603.",
  "hallucination_risk": 0.188,
  "sim_original_baseline": 0.923,
  "sim_original_contrastive": 0.701,
  "sim_baseline_contrastive": 0.812,
  "embedding_backend": "openai",
  "timestamp": "2024-01-01T00:00:00Z"
}
```

The optional `backend` field on the request (`"backend": "openai"` or `"backend": "anthropic"`) overrides the `LLM_BACKEND` env var for that call.

## How it works

```
[architecture diagram coming in M5]
```

The core idea is borrowed from Visual Contrastive Decoding (3D-VCD): pit a "noisy" decoding path against a normal one and use the divergence as a hallucination signal — transferred here to text LLMs with no GPU or training required.

**Live (M2):**

1. Re-query model with the original question → **baseline completion**
2. Re-query with a perturbed prompt → **contrastive completion**
   - Perturbation strips sentences containing named entities (capitalised words) and numbers, shuffles the remainder, and prepends "Briefly," — this degrades factual anchoring without losing topic context.
3. Return a `SamplerResult(original_answer, baseline_completion, contrastive_completion)`

**Live (M3):**

4. Embed all three texts and compute pairwise cosine similarity → `hallucination_risk = 1 − mean(sim_ob, sim_oc)` ∈ [0, 1]
   - Uses `text-embedding-3-small` if `OPENAI_API_KEY` is set; falls back to pure-Python TF unigram cosine (zero extra deps).
5. JSON report written with `--output report.json`

**Live (M4):**

6. FastAPI `/detect` endpoint returning a JSON report: `hallucination_risk`, three pairwise cosine similarities (`sim_original_baseline`, `sim_original_contrastive`, `sim_baseline_contrastive`), `embedding_backend`, and `timestamp`
7. Browser demo at `/` renders a colour-coded risk badge (green < 0.35 / yellow 0.35–0.65 / red > 0.65) and a three-panel similarity breakdown

**Planned (M5+):**

8. Self-check chain-of-thought critique pass

## Configuration

Set these environment variables (copy `.env.example` to `.env`):

| Variable | Values | Description |
|---|---|---|
| `LLM_BACKEND` | `anthropic` \| `openai` | Which LLM provider to use |
| `ANTHROPIC_API_KEY` | string | API key for Anthropic Claude |
| `OPENAI_API_KEY` | string | API key for OpenAI |

## Roadmap

- [x] M1 — scaffold + readme
- [x] M2 — contrastive sampler (LLM backend abstraction + prompt perturbation)
- [x] M3 — scorer + Rich CLI output + JSON report export
- [x] M4 — FastAPI `/detect` endpoint + HTML demo page
- [ ] M5 — CLI polish + README GIF + architecture diagram

## License

MIT — see [LICENSE](LICENSE).
