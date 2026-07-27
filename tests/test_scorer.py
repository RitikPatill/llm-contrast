"""Tests for scorer.py — all offline, no API calls."""
import asyncio

import numpy as np
import pytest

from llm_contrast.sampler import SamplerResult
from llm_contrast.scorer import ScoreResult, _cosine, _embed_unigram, score


def _make_result(original, baseline, contrastive):
    return SamplerResult(
        original_answer=original,
        baseline_completion=baseline,
        contrastive_completion=contrastive,
    )


def _run_score_unigram(sampler_result: SamplerResult) -> ScoreResult:
    """Force the unigram path by calling score with backend='unigram'."""
    return asyncio.run(score(sampler_result, backend="unigram"))


# ---------------------------------------------------------------------------
# _embed_unigram
# ---------------------------------------------------------------------------

def test_embed_unigram_shape():
    texts = ["hello world", "foo bar"]
    matrix = _embed_unigram(texts)
    assert matrix.shape[0] == 2
    assert matrix.shape[1] > 0  # vocab_size > 0
    assert (matrix >= 0).all()


def test_embed_unigram_all_same():
    texts = ["hello world", "hello world", "hello world"]
    matrix = _embed_unigram(texts)
    assert matrix.shape[0] == 3
    # All rows should be identical
    np.testing.assert_array_equal(matrix[0], matrix[1])
    np.testing.assert_array_equal(matrix[0], matrix[2])


# ---------------------------------------------------------------------------
# _cosine
# ---------------------------------------------------------------------------

def test_cosine_self_similarity():
    v = np.array([1.0, 2.0, 3.0])
    assert abs(_cosine(v, v) - 1.0) < 1e-6


def test_cosine_orthogonal():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(_cosine(a, b)) < 1e-6


# ---------------------------------------------------------------------------
# score()
# ---------------------------------------------------------------------------

def test_score_identical_texts():
    text = "The quick brown fox jumps over the lazy dog."
    result = _make_result(text, text, text)
    sr = _run_score_unigram(result)
    assert sr.hallucination_risk < 0.1


def test_score_divergent_texts():
    original = "Napoleon Bonaparte was born in Corsica in 1769."
    baseline = "The mitochondria is the powerhouse of the cell in biology."
    contrastive = "Python programming language was created by Guido van Rossum."
    result = _make_result(original, baseline, contrastive)
    sr = _run_score_unigram(result)
    assert sr.hallucination_risk > 0.5


def test_score_returns_dataclass():
    result = _make_result("answer text", "baseline text", "contrastive text here")
    sr = _run_score_unigram(result)
    assert isinstance(sr, ScoreResult)
    for field in ("hallucination_risk", "sim_original_baseline", "sim_original_contrastive", "sim_baseline_contrastive"):
        val = getattr(sr, field)
        assert 0.0 <= val <= 1.0, f"{field}={val} out of [0,1]"
    assert sr.embedding_backend == "unigram"
