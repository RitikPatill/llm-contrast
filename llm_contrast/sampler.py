import asyncio
import os
import random
import re
from dataclasses import dataclass

import anthropic
import openai
from dotenv import load_dotenv

load_dotenv()


@dataclass
class SamplerResult:
    original_answer: str
    baseline_completion: str
    contrastive_completion: str


def _perturb_question(question: str) -> str:
    sentences = re.split(r'(?<=[.!?])\s+', question.strip())
    # Strip sentences with numbers or capitalized words (named entities)
    filtered = [s for s in sentences if not re.search(r'\d', s) and not re.search(r'\b[A-Z][a-z]+\b', s)]
    if not filtered:
        filtered = sentences
    random.shuffle(filtered)
    return "Briefly, " + " ".join(filtered)


async def _call_anthropic(prompt: str, model: str = "claude-haiku-4-5-20251001") -> str:
    client = anthropic.AsyncAnthropic()
    response = await client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


async def _call_openai(prompt: str, model: str = "gpt-4o-mini") -> str:
    client = openai.AsyncOpenAI()
    response = await client.chat.completions.create(
        model=model,
        max_tokens=512,
        temperature=0.7,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


async def sample(question: str, answer: str, backend: str | None = None) -> SamplerResult:
    if backend is None:
        backend = os.environ.get("LLM_BACKEND", "anthropic")

    backend = backend.lower()
    if backend == "anthropic":
        call_fn = _call_anthropic
    elif backend == "openai":
        call_fn = _call_openai
    else:
        raise ValueError(f"Unknown LLM_BACKEND: {backend!r}")

    baseline_prompt = f"Answer the following question concisely:\n\n{question}"
    contrastive_prompt = f"Answer the following question concisely:\n\n{_perturb_question(question)}"

    baseline_completion, contrastive_completion = await asyncio.gather(
        call_fn(baseline_prompt),
        call_fn(contrastive_prompt),
    )

    return SamplerResult(
        original_answer=answer,
        baseline_completion=baseline_completion,
        contrastive_completion=contrastive_completion,
    )
