import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from llm_contrast.sampler import _perturb_question, sample


def test_sample_anthropic(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "anthropic")
    mock = AsyncMock(return_value="mocked")
    with patch("llm_contrast.sampler._call_anthropic", mock):
        result = asyncio.run(sample("Who was Einstein?", "A physicist."))
    assert result.original_answer == "A physicist."
    assert result.baseline_completion == "mocked"
    assert result.contrastive_completion == "mocked"
    assert mock.call_count == 2


def test_sample_openai(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "openai")
    mock = AsyncMock(return_value="mocked")
    with patch("llm_contrast.sampler._call_openai", mock):
        result = asyncio.run(sample("What is gravity?", "A force."))
    assert result.original_answer == "A force."
    assert result.baseline_completion == "mocked"
    assert result.contrastive_completion == "mocked"
    assert mock.call_count == 2


def test_perturb_question_returns_string():
    original = "Who wrote Hamlet in 1603?"
    perturbed = _perturb_question(original)
    assert isinstance(perturbed, str)
    assert len(perturbed) > 0
    assert perturbed != original


def test_sample_invalid_backend_raises(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "unknown")
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        asyncio.run(sample("Q?", "A."))
