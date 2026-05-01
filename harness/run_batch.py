"""
CUJBench parallel batch eval runner.

Starts a single shared tool server, then fans out all (scenario × model × baseline)
combinations using asyncio.  Each model has its own asyncio.Semaphore sourced from
batch_config.json so concurrency is capped per-model without blocking other models.

Usage:
    # Smoke test (5 scenarios × 6 models × 3 baselines = 90 runs)
    uv run python -m harness.run_batch --smoke

    # Full evaluation (all scenarios)
    uv run python -m harness.run_batch

    # Custom slice via env overrides
    SCENARIOS="SCEN-001-baseline SCEN-005-cart-failure" \\
    MODELS="anthropic/claude-sonnet-4.6" \\
    BASELINES="agent-full" \\
        uv run python -m harness.run_batch --output results/myrun

    # Point at a custom config
    uv run python -m harness.run_batch --config path/to/batch_config.json
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import socket
import threading
import time

from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent.parent / ".env", override=False)

import httpx
import typer
import uvicorn
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from harness.run_eval import DEFAULT_MAX_STEPS, _find_scenarios_dir, next_trial_dir, run_single
from harness.server import app as server_app

console = Console()
cli = typer.Typer(add_completion=False)

# ── Defaults (same roster as scripts/run_batch.sh) ───────────────────────────

_SMOKE_SCENARIOS = [
    "SCEN-001-baseline",
    "SCEN-004-product-catalog-null",
    "SCEN-043-browse-recommendation-cache-failure",
    "SCEN-049-reviews-llm-rate-limit",
    "SCEN-113-ts-checkout-fragment-500",
]

_DEFAULT_MODELS = [
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-5.4",
    "google/gemini-3.1-pro-preview",
    "qwen/qwen3-vl-235b-a22b-instruct",
    "z-ai/glm-4.6v",
    "meta-llama/llama-4-scout:groq",
]

_DEFAULT_BASELINES = ["baseline-retrieval", "agent-browser-only", "agent-full"]

# ── Server helpers ────────────────────────────────────────────────────────────


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _start_shared_server(port: int) -> str:
    """Start one uvicorn instance in a daemon thread. Returns the server URL."""
    config = uvicorn.Config(server_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(40):
        try:
            if httpx.get(f"{url}/health", timeout=1.0).status_code == 200:
                return url
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError("Shared tool server did not start in time")


# ── Async core ────────────────────────────────────────────────────────────────


async def _run_one(
    run: dict,
    semaphore: asyncio.Semaphore,
    server_url: str,
    output: pathlib.Path,
    max_steps: int,
    progress: Progress,
    task_id,
) -> dict:
    """Acquire per-model semaphore, then execute one eval run in a thread."""
    async with semaphore:
        try:
            result = await asyncio.to_thread(
                run_single,
                scenario_id=run["scenario_id"],
                model=run["model"],
                baseline=run["baseline"],
                max_steps=max_steps,
                output=output,
                server_url=server_url,
            )
        except Exception as exc:
            result = {
                "scenario_id": run["scenario_id"],
                "model_id": run["model"],
                "baseline": run["baseline"],
                "error": str(exc),
            }
        progress.advance(task_id)
        return result


async def _batch_async(
    runs: list[dict],
    semaphores: dict[str, asyncio.Semaphore],
    server_url: str,
    output: pathlib.Path,
    max_steps: int,
) -> list[dict]:
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Running evals", total=len(runs))
        results = await asyncio.gather(
            *[
                _run_one(
                    run=run,
                    semaphore=semaphores[run["model"]],
                    server_url=server_url,
                    output=output,
                    max_steps=max_steps,
                    progress=progress,
                    task_id=task_id,
                )
                for run in runs
            ]
        )
    return list(results)


# ── CLI ───────────────────────────────────────────────────────────────────────


@cli.command()
def run(
    output: pathlib.Path = typer.Option(
        None,
        help="Trial directory. Defaults to auto-created results/trial_NNN_TIMESTAMP.",
    ),
    max_steps: int = typer.Option(
        DEFAULT_MAX_STEPS, help="Max agent steps (ignored for baseline-retrieval)."
    ),
    config: pathlib.Path = typer.Option(
        pathlib.Path("batch_config.json"),
        help="Path to batch_config.json.",
    ),
    smoke: bool = typer.Option(False, "--smoke", help="Run smoke subset (5 scenarios)."),
) -> None:
    """Run parallel batch eval with per-model concurrency limits from batch_config.json."""

    # ── Load config ───────────────────────────────────────────────────────────
    if config.exists():
        cfg = json.loads(config.read_text())
    else:
        console.print(f"[yellow]Warning: {config} not found — using default_concurrency=1[/yellow]")
        cfg = {}

    model_concurrency: dict[str, int] = cfg.get("model_concurrency", {})
    default_concurrency: int = cfg.get("default_concurrency", 1)

    # ── Build run list ────────────────────────────────────────────────────────
    scenarios_env = os.environ.get("SCENARIOS", "")
    models_env = os.environ.get("MODELS", "")
    baselines_env = os.environ.get("BASELINES", "")

    scenarios_dir = _find_scenarios_dir()

    if smoke:
        scenarios = _SMOKE_SCENARIOS
    elif scenarios_env:
        scenarios = scenarios_env.split()
    else:
        scenarios = sorted(p.name for p in scenarios_dir.iterdir() if p.name.startswith("SCEN"))

    models: list[str] = models_env.split() if models_env else _DEFAULT_MODELS
    baselines: list[str] = baselines_env.split() if baselines_env else _DEFAULT_BASELINES

    valid_scenarios = [s for s in scenarios if (scenarios_dir / s).exists()]
    skipped_scenarios = len(scenarios) - len(valid_scenarios)

    runs = [
        {"scenario_id": s, "model": m, "baseline": b}
        for s in valid_scenarios
        for m in models
        for b in baselines
    ]

    if output is None:
        output = next_trial_dir()
    output.mkdir(parents=True, exist_ok=True)

    # ── Print plan ────────────────────────────────────────────────────────────
    console.print("[bold]CUJBench parallel batch eval[/bold]")
    console.print(
        f"  Scenarios  : {len(valid_scenarios)}"
        + (f" ({skipped_scenarios} not found, skipped)" if skipped_scenarios else "")
    )
    console.print(f"  Models     : {len(models)}")
    console.print(f"  Baselines  : {len(baselines)}")
    console.print(f"  Total runs : {len(runs)}")
    console.print(f"  Output     : {output}")
    console.print()

    # Per-model concurrency summary
    table = Table(title="Per-model concurrency", show_header=True, header_style="bold")
    table.add_column("Model")
    table.add_column("Max concurrent", justify="right")
    for m in models:
        limit = model_concurrency.get(m, default_concurrency)
        table.add_row(m, str(limit))
    console.print(table)
    console.print()

    # ── Start shared server ───────────────────────────────────────────────────
    port = _find_free_port()
    console.print(f"Starting shared tool server on port {port} ...")
    server_url = _start_shared_server(port)
    console.print(f"  [green]Ready at {server_url}[/green]")
    console.print()

    # ── Build semaphores and run ──────────────────────────────────────────────
    semaphores = {
        m: asyncio.Semaphore(model_concurrency.get(m, default_concurrency)) for m in models
    }

    results = asyncio.run(
        _batch_async(
            runs=runs,
            semaphores=semaphores,
            server_url=server_url,
            output=output,
            max_steps=max_steps,
        )
    )

    # ── Aggregate and save summary ────────────────────────────────────────────
    completed = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    summary = {
        "total": len(runs),
        "completed": len(completed),
        "failed": len(failed),
        "runs": results,
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    # ── Print summary table ───────────────────────────────────────────────────
    console.print("\n[bold]Summary[/bold]")
    console.print(f"  Completed : {len(completed)} / {len(runs)}")
    if failed:
        console.print(f"  [red]Failed    : {len(failed)}[/red]")
        for r in failed[:5]:
            console.print(
                f"    {r.get('baseline')} | {r.get('model_id')} | {r.get('scenario_id')}: {r.get('error')}"
            )
        if len(failed) > 5:
            console.print(f"    ... and {len(failed) - 5} more (see summary.json)")

    if completed:
        rc_correct = sum(1 for r in completed if r.get("scores", {}).get("rc_correct", False))
        console.print(
            f"  rc_correct: {rc_correct} / {len(completed)} ({rc_correct / len(completed):.0%})"
        )

    console.print(f"\n[dim]Full results: {summary_path}[/dim]")

    if failed:
        raise typer.Exit(1)


if __name__ == "__main__":
    cli()
