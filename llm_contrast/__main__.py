import typer

app = typer.Typer(help="Zero-reference hallucination detection via contrastive sampling.")

@app.command()
def detect(
    question: str = typer.Option(..., help="The question that was posed to the LLM."),
    answer: str = typer.Option(..., help="The LLM answer to evaluate."),
):
    """Detect hallucination risk in a given question/answer pair."""
    raise NotImplementedError("detect command coming in M2")

def main():
    app()

if __name__ == "__main__":
    main()
