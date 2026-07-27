import os
import re
from dataclasses import dataclass

import numpy as np

from llm_contrast.sampler import SamplerResult


@dataclass
class ScoreResult:
    hallucination_risk: float
    sim_original_baseline: float
    sim_original_contrastive: float
    sim_baseline_contrastive: float
    embedding_backend: str  # "openai" | "unigram"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _embed_unigram(texts: list[str]) -> np.ndarray:
    """TF vector embedding over unigram vocabulary. No extra deps beyond numpy."""
    tokenize = lambda t: re.split(r"\W+", t.lower())
    tokenized = [tokenize(t) for t in texts]
    vocab = sorted({tok for toks in tokenized for tok in toks if tok})
    vocab_index = {tok: i for i, tok in enumerate(vocab)}
    matrix = np.zeros((len(texts), len(vocab)), dtype=float)
    for row, toks in enumerate(tokenized):
        for tok in toks:
            if tok in vocab_index:
                matrix[row, vocab_index[tok]] += 1.0
    return matrix


async def _embed_openai(texts: list[str]) -> np.ndarray:
    import openai  # already in requirements

    client = openai.AsyncOpenAI()
    response = await client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    return np.array(vectors, dtype=float)


def _select_backend() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        try:
            import openai  # noqa: F401
            return "openai"
        except ImportError:
            pass
    return "unigram"


async def score(result: SamplerResult, backend: str | None = None) -> ScoreResult:
    if backend is None:
        backend = _select_backend()

    texts = [
        result.original_answer,
        result.baseline_completion,
        result.contrastive_completion,
    ]

    if backend == "openai":
        matrix = await _embed_openai(texts)
        embedding_backend = "openai"
    else:
        matrix = _embed_unigram(texts)
        embedding_backend = "unigram"

    sim_ob = _cosine(matrix[0], matrix[1])
    sim_oc = _cosine(matrix[0], matrix[2])
    sim_bc = _cosine(matrix[1], matrix[2])

    risk = float(np.clip(1.0 - (sim_ob + sim_oc) / 2.0, 0.0, 1.0))

    return ScoreResult(
        hallucination_risk=risk,
        sim_original_baseline=float(np.clip(sim_ob, 0.0, 1.0)),
        sim_original_contrastive=float(np.clip(sim_oc, 0.0, 1.0)),
        sim_baseline_contrastive=float(np.clip(sim_bc, 0.0, 1.0)),
        embedding_backend=embedding_backend,
    )
