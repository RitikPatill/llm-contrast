# LLM-Contrast: Hallucination Detector via Contrastive Sampling

> Detect LLM hallucinations in real-time by comparing contrastive completions and scoring factual consistency.

![demo](demo/demo.gif)

## What it is

`llm-contrast` is a zero-reference hallucination detection tool for LLM outputs. Given a question and a candidate answer, it re-queries the model twice — once with the original prompt (baseline) and once with a context-stripped, perturbed version (contrastive) — then embeds all three texts and measures semantic divergence. The result is a `hallucination_risk` float in [0, 1].

The approach transfers the core intuition from Visual Contrastive Decoding (3D-VCD) to text LLMs: pit a degraded decoding path against a normal one and use the divergence as a signal. No reference corpus, no RAG pipeline, no fine-tuning — only an API key.

## Quickstart

```bash
git clone https://github.com/RitikPatill/llm-contrast.git
cd llm-contrast
pip install -e .
cp .env.example .env          # then fill in ANTHROPIC_API_KEY or OPENAI_API_KEY
```

Run a detection:

```bash
python -m llm_contrast detect \
  --question "Who wrote Hamlet?" \
  --answer "Hamlet was written by William Shakespeare in 1603."
```

Run tests (no API keys required):

```bash
pytest tests/
```

Start the API server:

```bash
uvicorn llm_contrast.app:app --reload
# http://localhost:8000        — interactive HTML demo
# http://localhost:8000/docs  — Swagger UI
```

## Usage

**CLI.** Pass `--question` and `--answer`. Add `--output report.json` to write a full JSON report. The Rich-formatted output shows pairwise similarity scores and the final risk value colour-coded by severity.

**API.** POST a JSON body to `/detect`:

```bash
curl -s -X POST http://localhost:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"question": "Who invented the telephone?", "answer": "Alexander Graham Bell patented the telephone in 1876."}' \
  | python -m json.tool
```

Response includes `hallucination_risk`, three pairwise cosine similarities, `embedding_backend`, and a timestamp. Pass `"backend": "openai"` or `"backend": "anthropic"` to override the `LLM_BACKEND` env var per request.

**Browser demo.** The `/` route serves an HTML form with a live risk badge (green < 0.35 / yellow 0.35–0.65 / red > 0.65) and a three-panel similarity breakdown — no JavaScript framework required.

## Architecture

```
Question + Candidate Answer
          |
          +-----------------------------+
          |                             |
          v                             v
 baseline_prompt               contrastive_prompt
 "Answer concisely: {Q}"       "Briefly, {perturbed Q}"
          |                             |
          v                             v
  LLM call (async)           LLM call (async)
          |                             |
          +-------------+---------------+
                        |
                        v
             Embed all three texts
         (OpenAI text-embedding-3-small
          OR TF unigram cosine fallback)
                        |
                        v
       Pairwise cosine similarity matrix
       hallucination_risk = 1 - mean(sim_ob, sim_oc)
                   clamped to [0, 1]
```

## Project structure

```
llm_contrast/       core package: sampler, scorer, FastAPI app, CLI entry point
tests/              unit tests for sampler, scorer, and API (no API keys needed)
demo/               demo.gif and the VHS tape used to record it
setup.py            installable package definition
requirements.txt    pinned dependencies including dev/test extras
.env.example        environment variable template
```

## Configuration

| Variable | Required | Description |
|---|---|---|
| `LLM_BACKEND` | No (default: `anthropic`) | LLM provider: `anthropic` or `openai` |
| `ANTHROPIC_API_KEY` | If backend=anthropic | Anthropic Claude API key |
| `OPENAI_API_KEY` | If backend=openai or for embeddings | OpenAI API key; also enables `text-embedding-3-small` scoring |

## Known limitations

- **Score instability on short answers.** The unigram fallback embedder is sensitive to answer length. Use the OpenAI embedding backend for texts under ~10 words.
- **Consistent hallucinations pass undetected.** Zero-reference by design means the tool cannot distinguish between a model that hallucinates the same wrong fact each time and one that is correct.
- **Perturbation degrades gracefully on entity-free questions.** If a question contains no named entities or numbers, the perturbed prompt may be nearly identical to the original, collapsing `sim_oc` toward 1.
- **Latency.** Each call fires two async LLM completions and one embedding request — expect 3–8 seconds end-to-end on standard API tiers.

## Roadmap

- [ ] Streaming `/detect` endpoint that flushes partial scores as each LLM call completes
- [ ] Self-check chain-of-thought pass where the model critiques its own answer before scoring
- [ ] Batch CLI mode to evaluate a JSONL file of Q&A pairs and produce aggregate statistics
- [ ] Configurable perturbation strategies (entity masking, sentence shuffling, paraphrase)
- [ ] OpenTelemetry trace export for latency profiling in production environments

## License

MIT — see [LICENSE](LICENSE).

---

Built autonomously by [autodev](https://github.com/RitikPatill/autodev),
a multi-agent orchestrator I designed. Each commit in this repo was
authored by me; the implementation work was performed by Sonnet under
the orchestrator's control. Read the orchestrator's README to see how.
