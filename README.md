# llm-contrast

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://img.shields.io/badge/CI-coming_soon-lightgrey)

Zero-reference hallucination detection for LLM outputs via contrastive sampling.

## What it does

`llm-contrast` detects hallucinations in LLM answers without needing a reference corpus or RAG pipeline. It re-queries the model with a context-stripped prompt to create a contrastive completion, then measures semantic divergence between the original answer, a baseline completion, and the contrastive completion. The result is a `hallucination_risk` score in [0, 1].

## Status — M1 (current)

The repository scaffold is complete and installable.

| Component | State |
|---|---|
| `llm_contrast/` Python package | present |
| `setup.py` + `pip install -e .` | works |
| `requirements.txt` | pinned |
| `.env.example` | present |
| MIT license | present |
| CLI entry point (`python -m llm_contrast detect`) | stub — raises `NotImplementedError` |
| Contrastive sampler, scorer, API server | M2 / M3 |

## Quick start

```bash
pip install -e .
```

The CLI parses arguments but detection is not yet implemented (M2):

```bash
python -m llm_contrast detect \
  --question "Who wrote Hamlet?" \
  --answer "Hamlet was written by William Shakespeare in 1603."
# NotImplementedError: detect command coming in M2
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

1. Re-query model with the same question → **baseline completion**
2. Re-query with a context-stripped / perturbed prompt → **contrastive completion**
3. Embed all three texts (original answer, baseline, contrastive)
4. Compute cosine similarity matrix + entropy → `hallucination_risk` ∈ [0, 1]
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
- [ ] M2 — contrastive sampler (LLM backend abstraction + prompt perturbation)
- [ ] M3 — scorer + `/detect` API endpoint
- [ ] M4 — HTML demo page + JSON report export
- [ ] M5 — CLI polish + README GIF + architecture diagram

## License

MIT — see [LICENSE](LICENSE).
