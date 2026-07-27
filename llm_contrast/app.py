from datetime import datetime

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from llm_contrast import sampler, scorer

app = FastAPI(title="llm-contrast", version="0.1.0")


class DetectRequest(BaseModel):
    question: str
    answer: str
    backend: str | None = None


class DetectResponse(BaseModel):
    question: str
    answer: str
    hallucination_risk: float
    sim_original_baseline: float
    sim_original_contrastive: float
    sim_baseline_contrastive: float
    embedding_backend: str
    timestamp: str


_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>llm-contrast — Hallucination Detector</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-gray-50 min-h-screen flex items-center justify-center p-6">
  <div class="bg-white rounded-2xl shadow-lg p-8 w-full max-w-2xl">
    <h1 class="text-2xl font-bold mb-1">llm-contrast</h1>
    <p class="text-gray-500 text-sm mb-6">Zero-reference hallucination detection via contrastive sampling</p>

    <label class="block text-sm font-medium text-gray-700 mb-1">Question</label>
    <textarea id="question" rows="3"
      class="w-full border border-gray-300 rounded-lg p-3 text-sm mb-4 focus:outline-none focus:ring-2 focus:ring-blue-400"
      placeholder="Who wrote Hamlet?"></textarea>

    <label class="block text-sm font-medium text-gray-700 mb-1">Candidate Answer</label>
    <textarea id="answer" rows="4"
      class="w-full border border-gray-300 rounded-lg p-3 text-sm mb-6 focus:outline-none focus:ring-2 focus:ring-blue-400"
      placeholder="Hamlet was written by William Shakespeare in 1603."></textarea>

    <button id="run-btn" onclick="runDetect()"
      class="w-full bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2.5 rounded-lg transition-colors">
      Run Detection
    </button>

    <div id="spinner" class="hidden mt-6 flex justify-center">
      <svg class="animate-spin h-8 w-8 text-blue-500" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
        <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
        <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z"></path>
      </svg>
    </div>

    <div id="error-box" class="hidden mt-6 bg-red-50 border border-red-300 text-red-700 rounded-lg p-4 text-sm"></div>

    <div id="result" class="hidden mt-6">
      <div id="badge" class="text-center text-4xl font-bold py-4 rounded-xl mb-4"></div>
      <div class="grid grid-cols-3 gap-3 text-center text-sm text-gray-600">
        <div class="bg-gray-50 rounded-lg p-3">
          <div class="font-medium text-gray-800 mb-1">orig ↔ baseline</div>
          <div id="sim-ob" class="text-lg font-semibold"></div>
        </div>
        <div class="bg-gray-50 rounded-lg p-3">
          <div class="font-medium text-gray-800 mb-1">orig ↔ contrastive</div>
          <div id="sim-oc" class="text-lg font-semibold"></div>
        </div>
        <div class="bg-gray-50 rounded-lg p-3">
          <div class="font-medium text-gray-800 mb-1">base ↔ contrastive</div>
          <div id="sim-bc" class="text-lg font-semibold"></div>
        </div>
      </div>
      <div id="embed-backend" class="mt-3 text-xs text-gray-400 text-center"></div>
    </div>
  </div>

  <script>
    async function runDetect() {
      const question = document.getElementById('question').value.trim();
      const answer = document.getElementById('answer').value.trim();
      const errBox = document.getElementById('error-box');
      const result = document.getElementById('result');
      const spinner = document.getElementById('spinner');

      errBox.classList.add('hidden');
      result.classList.add('hidden');

      if (!question || !answer) {
        errBox.textContent = 'Please fill in both fields.';
        errBox.classList.remove('hidden');
        return;
      }

      spinner.classList.remove('hidden');
      document.getElementById('run-btn').disabled = true;

      try {
        const resp = await fetch('/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question, answer }),
        });

        if (!resp.ok) {
          const text = await resp.text();
          throw new Error(`Server error ${resp.status}: ${text}`);
        }

        const data = await resp.json();
        const risk = data.hallucination_risk;

        const badge = document.getElementById('badge');
        if (risk < 0.35) {
          badge.className = 'text-center text-4xl font-bold py-4 rounded-xl mb-4 bg-green-100 text-green-700';
          badge.textContent = `Low risk — ${(risk * 100).toFixed(1)}%`;
        } else if (risk <= 0.65) {
          badge.className = 'text-center text-4xl font-bold py-4 rounded-xl mb-4 bg-yellow-100 text-yellow-700';
          badge.textContent = `Medium risk — ${(risk * 100).toFixed(1)}%`;
        } else {
          badge.className = 'text-center text-4xl font-bold py-4 rounded-xl mb-4 bg-red-100 text-red-700';
          badge.textContent = `High risk — ${(risk * 100).toFixed(1)}%`;
        }

        document.getElementById('sim-ob').textContent = data.sim_original_baseline.toFixed(3);
        document.getElementById('sim-oc').textContent = data.sim_original_contrastive.toFixed(3);
        document.getElementById('sim-bc').textContent = data.sim_baseline_contrastive.toFixed(3);
        document.getElementById('embed-backend').textContent = `embedding: ${data.embedding_backend}`;

        result.classList.remove('hidden');
      } catch (e) {
        errBox.textContent = e.message;
        errBox.classList.remove('hidden');
      } finally {
        spinner.classList.add('hidden');
        document.getElementById('run-btn').disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def root():
    return _HTML


@app.post("/detect", response_model=DetectResponse)
async def detect(req: DetectRequest) -> DetectResponse:
    sampler_result = await sampler.sample(req.question, req.answer, req.backend)
    score_result = await scorer.score(sampler_result)
    return DetectResponse(
        question=req.question,
        answer=req.answer,
        hallucination_risk=score_result.hallucination_risk,
        sim_original_baseline=score_result.sim_original_baseline,
        sim_original_contrastive=score_result.sim_original_contrastive,
        sim_baseline_contrastive=score_result.sim_baseline_contrastive,
        embedding_backend=score_result.embedding_backend,
        timestamp=datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
