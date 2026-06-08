from __future__ import annotations

import pathlib
import subprocess

import typer

from harness.run_batch import run as run_batch
from harness.run_eval import DEFAULT_MAX_STEPS
from harness.run_eval import run as run_eval

app = typer.Typer(add_completion=False, help="CUJBench CLI.", no_args_is_help=True)
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RESTORE_SCRIPT = REPO_ROOT / "scripts" / "restore_scenario_bundle.sh"


def _resolve_bundle(bundle: pathlib.Path | None) -> pathlib.Path:
    if bundle is not None:
        candidate = bundle.expanduser()
        if candidate.exists():
            return candidate.resolve()
        repo_candidate = (REPO_ROOT / candidate).resolve()
        if repo_candidate.exists():
            return repo_candidate
        raise typer.BadParameter(f"Bundle not found: {bundle}")

    bundles = sorted(ARTIFACTS_DIR.glob("*.tar.gz"))
    if not bundles:
        raise typer.BadParameter("No bundle found under artifacts/. Pass --bundle explicitly.")
    if len(bundles) > 1:
        joined = ", ".join(path.name for path in bundles)
        raise typer.BadParameter(
            f"Multiple bundles found under artifacts/: {joined}. Pass --bundle explicitly."
        )
    return bundles[0].resolve()


@app.command("eval")
def eval_command(
    scenario_id: str = typer.Option(..., help="e.g. SCEN-005-cart-failure"),
    model: str = typer.Option(..., help="LiteLLM model ID"),
    baseline: str = typer.Option(
        "agent-full", help="Baseline: agent-full, agent-browser-only, baseline-retrieval"
    ),
    max_steps: int = typer.Option(
        DEFAULT_MAX_STEPS,
        help="Max tool calls before the agent is stopped (ignored for baseline-retrieval)",
    ),
    output: pathlib.Path = typer.Option(
        None, help="Trial directory (default: auto-create results/trial_NNN_TIMESTAMP)"
    ),
    server_url: str | None = typer.Option(
        None,
        help="Use an existing tool server instead of starting the default local server.",
    ),
) -> None:
    """Run a single evaluation."""
    run_eval(
        scenario_id=scenario_id,
        model=model,
        baseline=baseline,
        max_steps=max_steps,
        output=output,
        server_url=server_url,
    )


@app.command("batch")
def batch_command(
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
    """Run batch evaluation."""
    run_batch(
        output=output,
        max_steps=max_steps,
        config=config,
        smoke=smoke,
    )


@app.command("restore")
def restore_command(
    bundle: pathlib.Path | None = typer.Option(
        None,
        help="Path to a released bundle. Defaults to the single bundle under artifacts/.",
    ),
    dest: pathlib.Path = typer.Option(
        pathlib.Path("."),
        help="Extraction destination. Defaults to the current working directory.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite existing files instead of preserving them.",
    ),
) -> None:
    """Restore a released scenario bundle into a workspace."""
    resolved_bundle = _resolve_bundle(bundle)
    resolved_dest = dest.expanduser().resolve()
    cmd = [
        "bash",
        str(RESTORE_SCRIPT),
        "--bundle",
        str(resolved_bundle),
        "--dest",
        str(resolved_dest),
    ]
    if force:
        cmd.append("--force")
    subprocess.run(cmd, check=True)


def main() -> None:
    app()
