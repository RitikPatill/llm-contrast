# llm-contrast

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://img.shields.io/badge/CI-coming_soon-lightgrey)

Zero-reference hallucination detection for LLM outputs via contrastive sampling.

## What it does

`llm-contrast` detects hallucinations in LLM answers without needing a reference corpus or RAG pipeline. It re-queries the model with a context-stripped prompt to create a contrastive completion, then measures semantic divergence between the original answer, a baseline completion, and the contrastive completion. The result is a `hallucination_risk` score in [0, 1].

## Status — M2 (current)

| Component | State |
|---|---|
| `llm_contrast/` Python package | present |
| `setup.py` + `pip install -e .` | works |
| `requirements.txt` | pinned |
| `.env.example` | present |
| MIT license | present |
| CLI entry point (`python -m llm_contrast detect`) | working (M2) |
| Contrastive sampler (`llm_contrast/sampler.py`) | working (M2) |
| Unit tests (`tests/test_sampler.py`) | 4 passing (M2) |
| Scorer + `/detect` API endpoint | M3 |

## Quick start

```bash
pip install -e .
```

Copy `.env.example` to `.env` and fill in your API key, then run:

```bash
python -m llm_contrast detect \
  --question "Who wrote Hamlet?" \
  --answer "Hamlet was written by William Shakespeare in 1603."
# baseline:    Shakespeare wrote Hamlet around 1600–1601. It is one of...
# contrastive: Hamlet is a play written around the early 1600s...
# (scoring coming in M3)
```

Run tests (no API keys needed):

```bash
pytest tests/
```

Start the API server *(coming in M3)*:

```bash
uvicorn llm_contrast.app:app --reload
```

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

**Planned (M3+):**

4. Embed all three texts and compute cosine similarity matrix + entropy → `hallucination_risk` ∈ [0, 1]
5. Optionally run a self-check chain-of-thought critique pass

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
- [ ] M3 — scorer + `/detect` API endpoint
- [ ] M4 — HTML demo page + JSON report export
- [ ] M5 — CLI polish + README GIF + architecture diagram

## License

MIT — see [LICENSE](LICENSE).
