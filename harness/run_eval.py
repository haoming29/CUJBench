"""
CUJBench eval runner.

Usage:
    # agent-full (full ReAct agent) — all models via OpenRouter
    uv run python -m harness.run_eval --scenario-id SCEN-005-cart-failure \
        --model anthropic/claude-sonnet-4.6

    # agent-browser-only (browser tools only)
    uv run python -m harness.run_eval --scenario-id SCEN-005-cart-failure \
        --model google/gemini-3.1-pro-preview --baseline agent-browser-only

    # baseline-retrieval (BM25 retrieval + single LLM call)
    uv run python -m harness.run_eval --scenario-id SCEN-005-cart-failure \
        --model anthropic/claude-sonnet-4.6 --baseline baseline-retrieval

    uv run python -m harness.run_eval --scenario-id SCEN-001-baseline \
        --model openai/gpt-5.4 --max-steps 10 --output results/

Evaluation model roster (all via OpenRouter — set OPENROUTER_API_KEY):
    anthropic/claude-sonnet-4.6
    openai/gpt-5.4
    google/gemini-3.1-pro-preview
    qwen/qwen3-vl-235b-a22b-instruct
    z-ai/glm-4.6v
    meta-llama/llama-4-scout:groq
"""

from __future__ import annotations

import json
import pathlib
import threading
import time
from datetime import datetime, timezone

# Load .env from repo root before anything else reads environment variables.
# This means keys in .env are available to LiteLLM without any shell setup.
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent.parent / ".env", override=False)

import os
import subprocess

import httpx
import typer
import uvicorn
from rich.console import Console

from harness.agent import make_agent
from harness.prompts import build_system_prompt, build_task_prompt
from harness.schemas import RootCauseSubmission
from harness.score import score_run
from harness.server import app as server_app
from harness.tools import SubmitRootCauseTool, make_browser_tools, make_tools

console = Console()
cli = typer.Typer(add_completion=False)

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8765
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
DEFAULT_MAX_STEPS = 15

RESULTS_ROOT = pathlib.Path("results")


def next_trial_dir(results_root: pathlib.Path = RESULTS_ROOT) -> pathlib.Path:
    """
    Return the next sequential trial directory: results/trial_NNN_TIMESTAMP.

    Scans results_root for existing trial_NNN_* directories and increments.
    Thread-safe enough for sequential use; batch runs should call this once
    and pass the path down.
    """
    results_root.mkdir(parents=True, exist_ok=True)
    existing = [
        p.name for p in results_root.iterdir() if p.is_dir() and p.name.startswith("trial_")
    ]
    nums = []
    for name in existing:
        parts = name.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            nums.append(int(parts[1]))
    n = (max(nums) + 1) if nums else 1
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M%S")
    return results_root / f"trial_{n:03d}_{ts}"


def _find_scenarios_dir() -> pathlib.Path:
    """Locate the scenarios/ directory, searching upward from repo root or worktree."""
    if env := os.environ.get("CUJBENCH_SCENARIOS_DIR"):
        return pathlib.Path(env)
    try:
        common_dir = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        candidate = pathlib.Path(common_dir).parent / "scenarios"
        if candidate.exists():
            return candidate
    except Exception:
        pass
    return pathlib.Path("scenarios")


_server_started = False


def _start_server() -> None:
    global _server_started
    if _server_started:
        return
    config = uvicorn.Config(server_app, host=SERVER_HOST, port=SERVER_PORT, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(40):
        try:
            if httpx.get(f"{SERVER_URL}/health", timeout=1.0).status_code == 200:
                _server_started = True
                return
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError("Tool server did not start in time")


def _extract_tool_calls(agent) -> list[str]:
    """Extract ordered list of tool names from smolagents agent memory."""
    calls = []
    for step in getattr(agent.memory, "steps", []):
        for tc in getattr(step, "tool_calls", []) or []:
            name = getattr(tc, "name", None) or getattr(tc, "tool_name", None)
            if name and name not in ("final_answer",):
                calls.append(name)
    return calls


def _extract_full_transcript(agent, termination_error: Exception | None = None) -> dict:
    """
    Serialize the full agent step trace from smolagents memory.

    Each ActionStep captures:
      - model_output: the model's reasoning text before the tool call
      - tool_calls: list of {name, arguments, id}
      - observations: the tool execution result (as string)
      - token_usage: {input_tokens, output_tokens, total_tokens}
      - timing: {start_time, end_time, duration_s}
      - error: error message if the step failed

    model_input_messages (full conversation history per step) is intentionally
    omitted to keep files manageable; observations contain all tool outputs.
    """
    steps = []
    total_input = 0
    total_output = 0

    for step in getattr(agent.memory, "steps", []):
        step_type = type(step).__name__

        # ActionStep: one model call + optional tool invocation
        if step_type == "ActionStep":
            tool_calls_data = []
            for tc in getattr(step, "tool_calls", []) or []:
                name = getattr(tc, "name", None) or getattr(tc, "tool_name", None)
                arguments = getattr(tc, "arguments", None)
                # arguments may already be a dict or a JSON string
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except Exception:
                        pass  # keep as string if not valid JSON
                tool_calls_data.append(
                    {
                        "name": name,
                        "arguments": arguments,
                        "id": getattr(tc, "id", None),
                    }
                )

            timing = getattr(step, "timing", None)
            timing_data = None
            if timing is not None:
                start = getattr(timing, "start_time", None)
                end = getattr(timing, "end_time", None)
                timing_data = {
                    "start_time": start,
                    "end_time": end,
                    "duration_s": round(end - start, 3) if (start and end) else None,
                }

            usage = getattr(step, "token_usage", None)
            usage_data = None
            if usage is not None:
                in_t = getattr(usage, "input_tokens", 0) or 0
                out_t = getattr(usage, "output_tokens", 0) or 0
                usage_data = {
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "total_tokens": in_t + out_t,
                }
                total_input += in_t
                total_output += out_t

            error = getattr(step, "error", None)
            error_data = None
            if error is not None:
                if hasattr(error, "dict"):
                    try:
                        error_data = error.dict()
                    except Exception:
                        error_data = {"type": type(error).__name__, "message": str(error)}
                else:
                    error_data = {"type": type(error).__name__, "message": str(error)}

            steps.append(
                {
                    "step_number": getattr(step, "step_number", None),
                    "type": "action",
                    "model_output": getattr(step, "model_output", None),
                    "tool_calls": tool_calls_data,
                    "observations": getattr(step, "observations", None),
                    "error": error_data,
                    "token_usage": usage_data,
                    "timing": timing_data,
                }
            )

        elif step_type == "FinalAnswerStep":
            steps.append(
                {
                    "type": "final_answer",
                    "output": str(getattr(step, "output", "")),
                }
            )

    # AgentGenerationError is re-raised by smolagents rather than stored in
    # step.error — attach it to the last ActionStep so it's visible in the transcript.
    if termination_error is not None:
        last_action = next(
            (s for s in reversed(steps) if s.get("type") == "action"),
            None,
        )
        if last_action is not None and last_action.get("error") is None:
            if hasattr(termination_error, "dict"):
                try:
                    last_action["error"] = termination_error.dict()
                except Exception:
                    last_action["error"] = {
                        "type": type(termination_error).__name__,
                        "message": str(termination_error),
                    }
            else:
                last_action["error"] = {
                    "type": type(termination_error).__name__,
                    "message": str(termination_error),
                }

    return {
        "steps": steps,
        "total_token_usage": {
            "input_tokens": total_input,
            "output_tokens": total_output,
            "total_tokens": total_input + total_output,
        },
    }


def _model_slug(model_id: str) -> str:
    """Convert model ID to a filesystem-safe slug."""
    return model_id.replace("/", "_").replace(":", "_")


def _load_alert(scenario_id: str) -> dict | None:
    """Load alert.json for a scenario, stripping scenario_id to avoid leaking the fault name."""
    alert_path = _find_scenarios_dir() / scenario_id / "context" / "alert.json"
    if not alert_path.exists():
        return None
    try:
        raw = json.loads(alert_path.read_text())
        return {k: v for k, v in raw.items() if k != "scenario_id"}
    except Exception:
        return None


def _run_agent_full(
    scenario_id: str, model: str, max_steps: int, server_url: str
) -> tuple[list[str], dict | None, str, dict]:
    """Run agent-full (full ReAct agent). Returns (tool_calls, submission_dict, final_answer, transcript)."""
    tools = make_tools(scenario_id, server_url)
    submit_tool: SubmitRootCauseTool = next(t for t in tools if isinstance(t, SubmitRootCauseTool))
    agent = make_agent(
        model_id=model,
        tools=tools,
        max_steps=max_steps,
        system_prompt=build_system_prompt(max_steps=max_steps),
    )
    termination_error: Exception | None = None
    try:
        final_answer = agent.run(build_task_prompt(_load_alert(scenario_id)))
    except Exception as exc:
        termination_error = exc
        final_answer = str(exc)
    return (
        _extract_tool_calls(agent),
        submit_tool._submission,
        str(final_answer),
        _extract_full_transcript(agent, termination_error),
    )


def _run_agent_browser_only(
    scenario_id: str, model: str, max_steps: int, server_url: str
) -> tuple[list[str], dict | None, str, dict]:
    """Run agent-browser-only. Returns (tool_calls, submission_dict, final_answer, transcript)."""
    tools = make_browser_tools(scenario_id, server_url)
    submit_tool: SubmitRootCauseTool = next(t for t in tools if isinstance(t, SubmitRootCauseTool))
    agent = make_agent(
        model_id=model,
        tools=tools,
        max_steps=max_steps,
        system_prompt=build_system_prompt(max_steps=max_steps),
    )
    termination_error: Exception | None = None
    try:
        final_answer = agent.run(build_task_prompt(_load_alert(scenario_id)))
    except Exception as exc:
        termination_error = exc
        final_answer = str(exc)
    return (
        _extract_tool_calls(agent),
        submit_tool._submission,
        str(final_answer),
        _extract_full_transcript(agent, termination_error),
    )


def _run_baseline_retrieval(
    scenario_id: str, model: str
) -> tuple[list[str], dict | None, str, dict]:
    """Run baseline-retrieval (BM25 + single LLM call). Returns (tool_calls, submission_dict, response, transcript)."""
    from harness.baselines.baseline_retrieval import run_baseline_retrieval

    result = run_baseline_retrieval(
        scenario_id=scenario_id, model_id=model, scenarios_dir=_find_scenarios_dir()
    )
    submission_dict = result.get("submission")
    response = result.get("raw_response", "")
    # baseline-retrieval: no multi-step agent — transcript is the single LLM call
    token_usage = result.get("token_usage") or {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    transcript = {
        "steps": [
            {
                "type": "retrieval_call",
                "query": result.get("query", ""),
                "retrieved_chunks": result.get("retrieved_chunks", []),
                "raw_response": response,
                "token_usage": token_usage,
            }
        ],
        "total_token_usage": token_usage,
    }
    return [], submission_dict, response, transcript


def run_single(
    scenario_id: str,
    model: str,
    baseline: str,
    max_steps: int,
    output: pathlib.Path,
    server_url: str,
) -> dict:
    """
    Run one scenario/model/baseline combination against an already-running tool server.

    Output layout: output / scenario_id / baseline / model_slug /
      trajectory.json, transcript.json, scores.json

    Returns a result dict with keys: scenario_id, model_id, baseline, out_dir, scores.
    Suitable for direct invocation by harness/run_batch.py.
    """
    scenarios_dir = _find_scenarios_dir()
    ground_truth_dir = scenarios_dir / scenario_id / "ground_truth"

    out_dir = output / scenario_id / baseline / _model_slug(model)
    out_dir.mkdir(parents=True, exist_ok=True)

    if baseline == "agent-full":
        tool_calls, submission_dict, final_answer, transcript = _run_agent_full(
            scenario_id, model, max_steps, server_url
        )
    elif baseline == "agent-browser-only":
        tool_calls, submission_dict, final_answer, transcript = _run_agent_browser_only(
            scenario_id, model, max_steps, server_url
        )
    else:  # baseline-retrieval
        tool_calls, submission_dict, final_answer, transcript = _run_baseline_retrieval(
            scenario_id, model
        )

    submission = RootCauseSubmission(**submission_dict) if submission_dict else None

    trajectory = {
        "scenario_id": scenario_id,
        "baseline": baseline,
        "model_id": model,
        "tool_calls": tool_calls,
        "submission": submission_dict,
        "final_answer": final_answer,
    }
    (out_dir / "trajectory.json").write_text(json.dumps(trajectory, indent=2))
    (out_dir / "transcript.json").write_text(json.dumps(transcript, indent=2, default=str))

    score = score_run(
        scenario_id=scenario_id,
        model_id=model,
        submission=submission,
        tool_calls=tool_calls,
        ground_truth_dir=ground_truth_dir,
    )
    (out_dir / "scores.json").write_text(json.dumps(score.model_dump(), indent=2))

    return {
        "scenario_id": scenario_id,
        "model_id": model,
        "baseline": baseline,
        "out_dir": str(out_dir),
        "scores": score.model_dump(),
    }


@cli.command()
def run(
    scenario_id: str = typer.Option(..., help="e.g. SCEN-005-cart-failure"),
    model: str = typer.Option(
        ..., help="LiteLLM model ID, e.g. anthropic/claude-3-5-sonnet-20241022"
    ),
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
    """Run a single scenario with the specified baseline and model, save trajectory + scores."""
    if baseline not in ("agent-full", "agent-browser-only", "baseline-retrieval"):
        console.print(
            f"[red]Unknown baseline '{baseline}'. Choose agent-full, agent-browser-only, or baseline-retrieval.[/red]"
        )
        raise typer.Exit(1)

    scenarios_dir = _find_scenarios_dir()
    ground_truth_dir = scenarios_dir / scenario_id / "ground_truth"
    if not ground_truth_dir.exists():
        console.print(f"[red]Scenario not found: {scenario_id}[/red]")
        raise typer.Exit(1)

    if output is None:
        output = next_trial_dir()

    console.print(f"[bold]Scenario:[/bold] {scenario_id}")
    console.print(f"[bold]Baseline:[/bold] {baseline}")
    console.print(f"[bold]Model:[/bold]    {model}")
    console.print(f"[bold]Trial dir:[/bold] {output}")

    effective_server_url = server_url or SERVER_URL
    if server_url:
        console.print(f"[bold]Server:[/bold]   {server_url}")
    else:
        _start_server()

    result = run_single(
        scenario_id=scenario_id,
        model=model,
        baseline=baseline,
        max_steps=max_steps,
        output=output,
        server_url=effective_server_url,
    )

    score_data = result["scores"]
    console.print(f"[bold]Output:[/bold]   {result['out_dir']}")
    console.print("\n[bold]Results[/bold]")
    console.print(f"  submitted:          {score_data['submitted']}")
    console.print(f"  rc_correct:         {score_data['rc_correct']}")
    console.print(f"  component_correct:  {score_data['component_correct']}")
    console.print(f"  type_correct:       {score_data['type_correct']}")
    covered = score_data["mandatory_steps_covered"]
    total = score_data["mandatory_steps_total"]
    rate = covered / total if total else 0.0
    console.print(f"  mandatory_coverage: {rate:.0%}  ({covered}/{total})")
    console.print(f"  total_steps:        {score_data['total_steps']}")
    console.print(f"  extra_steps:        {score_data['extra_steps']}")
    console.print(f"\n[dim]Saved to {result['out_dir']}[/dim]")


if __name__ == "__main__":
    cli()
