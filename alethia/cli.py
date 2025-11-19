"""Console script for alethia."""

import json
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

import alethia

app = typer.Typer()
console = Console()


@app.command()
def main():
    """Console script for alethia."""
    console.print("Replace this message by putting your code into " "alethia.cli.main")
    console.print("See Typer documentation at https://typer.tiangolo.com/")


@app.command()
def select_model(
    dirty_file: Path = typer.Option(
        ..., "--dirty", "-d", help="Path to file with dirty entries (one per line)"
    ),
    reference_file: Path = typer.Option(
        ..., "--reference", "-r", help="Path to file with reference entries (one per line)"
    ),
    truth_file: Optional[Path] = typer.Option(
        None, "--truth", "-t", help="Path to file with truth labels (one per line)"
    ),
    models: List[str] = typer.Option(
        ["all-MiniLM-L6-v2", "all-mpnet-base-v2"],
        "--model", "-m",
        help="Models to evaluate (can be specified multiple times)"
    ),
    metric: str = typer.Option(
        "top1_accuracy",
        "--metric",
        help="Metric to optimize (top1_accuracy, mrr, f1_score, mean_confidence, etc.)"
    ),
    threshold: float = typer.Option(
        0.0,
        "--threshold",
        help="Similarity threshold for matching"
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Path to save comparison results as CSV"
    ),
    use_case: Optional[str] = typer.Option(
        None,
        "--use-case",
        help="Use predefined model list (speed_critical, general_purpose, maximum_quality, all)"
    ),
):
    """
    Select the best embedding model for your dataset.

    This command evaluates multiple embedding models on your specific data
    and recommends the best one based on actual performance metrics.

    Example:
        alethia select-model -d dirty.txt -r reference.txt -t truth.txt -m all-MiniLM-L6-v2 -m all-mpnet-base-v2
    """
    console.print("[bold blue]Alethia Model Selection Tool[/bold blue]\n")

    # Read input files
    try:
        with open(dirty_file) as f:
            dirty_entries = [line.strip() for line in f if line.strip()]

        with open(reference_file) as f:
            reference_entries = [line.strip() for line in f if line.strip()]

        truth_labels = None
        if truth_file:
            with open(truth_file) as f:
                truth_labels = [line.strip() for line in f if line.strip()]
    except Exception as e:
        console.print(f"[red]Error reading input files: {e}[/red]")
        raise typer.Exit(code=1)

    # Validate inputs
    if truth_labels and len(truth_labels) != len(dirty_entries):
        console.print(
            f"[red]Error: truth labels ({len(truth_labels)}) must match "
            f"dirty entries ({len(dirty_entries)})[/red]"
        )
        raise typer.Exit(code=1)

    # Use predefined model list if specified
    if use_case:
        model_list = alethia.get_recommended_models_for_evaluation(use_case=use_case)
        console.print(f"Using predefined model list for: [cyan]{use_case}[/cyan]")
    else:
        # Parse model list - handle both simple names and (name, type) tuples
        model_list = [(m, "sentence_transformer") for m in models]

    console.print(f"Evaluating {len(model_list)} models on {len(dirty_entries)} entries\n")

    # Run evaluation
    try:
        best_model, model_type, comparison_df = alethia.select_best_model(
            dirty_entries=dirty_entries,
            reference_entries=reference_entries,
            truth_labels=truth_labels,
            candidate_models=model_list,
            metric=metric,
            threshold=threshold,
            verbose=True,
        )

        # Display results in a nice table
        console.print("\n[bold green]✓ Evaluation Complete![/bold green]\n")
        console.print(f"[bold]Best Model:[/bold] {best_model} ({model_type})")

        # Create rich table for comparison
        table = Table(title="Model Comparison")
        table.add_column("Model", style="cyan")
        table.add_column("Type", style="magenta")

        # Add metric columns
        if "top1_accuracy" in comparison_df.columns:
            table.add_column("Accuracy", justify="right")
        if "mrr" in comparison_df.columns:
            table.add_column("MRR", justify="right")
        if "mean_confidence" in comparison_df.columns:
            table.add_column("Confidence", justify="right")
        if "total_time" in comparison_df.columns:
            table.add_column("Time (s)", justify="right")

        # Add rows
        for _, row in comparison_df.iterrows():
            row_data = [row["model_name"], row["model_type"]]

            if "top1_accuracy" in comparison_df.columns:
                acc = row["top1_accuracy"]
                row_data.append(f"{acc:.2%}" if acc is not None else "-")
            if "mrr" in comparison_df.columns:
                mrr = row["mrr"]
                row_data.append(f"{mrr:.4f}" if mrr is not None else "-")
            if "mean_confidence" in comparison_df.columns:
                conf = row["mean_confidence"]
                row_data.append(f"{conf:.4f}" if conf is not None else "-")
            if "total_time" in comparison_df.columns:
                time_val = row["total_time"]
                row_data.append(f"{time_val:.2f}" if time_val is not None else "-")

            table.add_row(*row_data)

        console.print(table)

        # Save results if requested
        if output:
            comparison_df.to_csv(output, index=False)
            console.print(f"\n[green]Results saved to: {output}[/green]")

    except Exception as e:
        console.print(f"[red]Error during evaluation: {e}[/red]")
        import traceback
        traceback.print_exc()
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
