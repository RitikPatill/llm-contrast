import pytest
from httpx import AsyncClient, ASGITransport

from llm_contrast.app import app
from llm_contrast.sampler import SamplerResult
from llm_contrast.scorer import ScoreResult


@pytest.mark.asyncio
async def test_health():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_detect_mocked(monkeypatch):
    async def fake_sample(question, answer, backend=None):
        return SamplerResult(
            original_answer=answer,
            baseline_completion="baseline",
            contrastive_completion="contrastive",
        )

    async def fake_score(result, backend=None):
        return ScoreResult(
            hallucination_risk=0.2,
            sim_original_baseline=0.8,
            sim_original_contrastive=0.75,
            sim_baseline_contrastive=0.9,
            embedding_backend="unigram",
        )

    monkeypatch.setattr("llm_contrast.app.sampler.sample", fake_sample)
    monkeypatch.setattr("llm_contrast.app.scorer.score", fake_score)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/detect",
            json={"question": "Who wrote Hamlet?", "answer": "Shakespeare."},
        )

    assert response.status_code == 200
    data = response.json()
    assert "hallucination_risk" in data
    assert 0.0 <= data["hallucination_risk"] <= 1.0
    assert data["timestamp"] != ""


@pytest.mark.asyncio
async def test_detect_missing_fields():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/detect", json={})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_root_returns_html():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "fetch" in response.text
