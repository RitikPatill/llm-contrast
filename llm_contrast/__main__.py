import asyncio
import json
import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

app = typer.Typer(help="Zero-reference hallucination detection via contrastive sampling.")
console = Console()


def _risk_color(risk: float) -> str:
    if risk < 0.35:
        return "green"
    if risk < 0.65:
        return "yellow"
    return "red"


def _sim_color(sim: float) -> str:
    if sim >= 0.65:
        return "green"
    if sim >= 0.35:
        return "yellow"
    return "red"


@app.command()
def detect(
    question: str = typer.Option(..., help="The question that was posed to the LLM."),
    answer: str = typer.Option(..., help="The LLM answer to evaluate."),
    output: Optional[Path] = typer.Option(None, help="Write JSON report to this path."),
    backend: Optional[str] = typer.Option(None, envvar="LLM_BACKEND"),
):
    """Detect hallucination risk in a given question/answer pair."""
    from llm_contrast.sampler import sample
    from llm_contrast.scorer import score

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task("Sampling…", total=None)
        sampler_result = asyncio.run(sample(question=question, answer=answer, backend=backend))

    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), transient=True) as progress:
        progress.add_task("Scoring…", total=None)
        score_result = asyncio.run(score(sampler_result))

    risk = score_result.hallucination_risk
    rc = _risk_color(risk)
    obc = _sim_color(score_result.sim_original_baseline)
    occ = _sim_color(score_result.sim_original_contrastive)

    content = (
        f"[bold]sim original↔baseline:[/bold]    [{obc}]{score_result.sim_original_baseline:.3f}[/{obc}]\n"
        f"[bold]sim original↔contrastive:[/bold] [{occ}]{score_result.sim_original_contrastive:.3f}[/{occ}]\n"
        f"[bold]embedding backend:[/bold]         {score_result.embedding_backend}\n\n"
        f"[bold]hallucination_risk:[/bold]        [{rc} bold]{risk:.3f}[/{rc} bold]"
    )
    console.print(Panel(content, title="[bold]llm-contrast result[/bold]", expand=False))

    if output is not None:
        report = {
            "question": question,
            "answer": answer,
            "hallucination_risk": score_result.hallucination_risk,
            "sim_original_baseline": score_result.sim_original_baseline,
            "sim_original_contrastive": score_result.sim_original_contrastive,
            "sim_baseline_contrastive": score_result.sim_baseline_contrastive,
            "embedding_backend": score_result.embedding_backend,
            "timestamp": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        output.write_text(json.dumps(report, indent=2))
        console.print(f"[dim]Report written to {output}[/dim]")


def main():
    app()


if __name__ == "__main__":
    main()
