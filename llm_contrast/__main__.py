import typer

app = typer.Typer(help="Zero-reference hallucination detection via contrastive sampling.")

@app.command()
def detect(
    question: str = typer.Option(..., help="The question that was posed to the LLM."),
    answer: str = typer.Option(..., help="The LLM answer to evaluate."),
):
    """Detect hallucination risk in a given question/answer pair."""
    import asyncio
    from llm_contrast.sampler import sample

    result = asyncio.run(sample(question=question, answer=answer))
    typer.echo(f"baseline:    {result.baseline_completion[:120]}")
    typer.echo(f"contrastive: {result.contrastive_completion[:120]}")
    typer.echo("(scoring coming in M3)")

def main():
    app()

if __name__ == "__main__":
    main()
