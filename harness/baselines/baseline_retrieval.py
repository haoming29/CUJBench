"""
baseline-retrieval: BM25 retrieval + single LLM call baseline.

Indexes curated text from the tool cache (logs, traces, network entries,
console, DOM snapshot text, CUJ report, browser storage, browser spans) using
BM25. The query is the failure alert description.
Retrieves top-k chunks, injects into a single prompt, asks the model to diagnose.

No tool loop — single completion. Tests whether structured iterative investigation
outperforms retrieval-augmented single-shot diagnosis.
"""

from __future__ import annotations

import json
import pathlib

from rank_bm25 import BM25Okapi
from smolagents import LiteLLMModel

from harness.prompts import build_baseline_retrieval_prompt, build_baseline_retrieval_system_prompt
from harness.root_cause_taxonomy import app_for_scenario, component_values, root_cause_type_values

# Tools whose text content is indexed (view_screenshot excluded — baseline-retrieval is text-only)
TOOL_CACHE_TOOLS = [
    "search_logs",
    "get_traces",
    "get_error_rate",
    "get_network_requests",
    "get_dom_snapshot",
    "get_browser_console",
    "get_recent_changes",
    "get_service_topology",
    "get_browser_storage",
    "get_cuj_report",
    "get_frontend_spans",
]
TOP_K = 20  # evidence chunks injected into the prompt


def _extract_chunks(tool_cache_dir: pathlib.Path) -> list[str]:
    """Flatten all tool cache JSON into text chunks for BM25 indexing."""
    chunks = []
    for tool in TOOL_CACHE_TOOLS:
        p = tool_cache_dir / f"{tool}.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        chunks.extend(_flatten_tool(tool, data))
    return chunks


def _flatten_tool(tool: str, data: object) -> list[str]:
    if tool == "get_cuj_report" and isinstance(data, dict):
        return _flatten_cuj_report(data)
    if tool == "get_frontend_spans" and isinstance(data, dict):
        return _flatten_frontend_spans(data)
    return _flatten(data, prefix=tool)


def _flatten_cuj_report(data: dict) -> list[str]:
    chunks: list[str] = []
    scalar_fields = (
        "cuj_id",
        "test_title",
        "passed",
        "passed_cleanly",
        "status",
        "expected_status",
        "duration_ms",
        "retry_count",
    )
    for field in scalar_fields:
        if field in data:
            chunks.append(f"get_cuj_report.{field}: {data[field]}")

    stats = data.get("stats")
    if isinstance(stats, dict):
        for key, value in stats.items():
            if value is not None:
                chunks.append(f"get_cuj_report.stats.{key}: {value}")

    for label in ("error", "first_failed_attempt", "last_attempt"):
        value = data.get(label)
        if value:
            chunks.extend(_flatten(value, prefix=f"get_cuj_report.{label}"))

    for attempt in data.get("attempts", []):
        index = attempt.get("index", "unknown")
        chunks.extend(_flatten(attempt, prefix=f"get_cuj_report.attempt_{index}"))

    return chunks


def _flatten_frontend_spans(data: dict) -> list[str]:
    chunks: list[str] = []
    if "count" in data:
        chunks.append(f"get_frontend_spans.count: {data['count']}")
    if data.get("hint"):
        chunks.append(f"get_frontend_spans.hint: {data['hint']}")
    if data.get("note"):
        chunks.append(f"get_frontend_spans.note: {data['note']}")
    if data.get("error"):
        chunks.append(f"get_frontend_spans.error: {data['error']}")

    traces = data.get("traces", {})
    if not isinstance(traces, dict):
        return chunks

    for trace_id, trace in traces.items():
        spans = trace.get("spans", {})
        if not isinstance(spans, dict):
            continue
        for artifact_id, span in spans.items():
            operation = span.get("operationName", "unknown")
            chunks.append(
                f"get_frontend_spans.trace:{trace_id[:8]}.span:{artifact_id}.operationName: {operation}"
            )
            if span.get("duration") is not None:
                chunks.append(
                    f"get_frontend_spans.trace:{trace_id[:8]}.span:{artifact_id}.duration: {span['duration']}"
                )
            for tag in span.get("tags", []):
                key = tag.get("key")
                value = tag.get("value")
                if key and value not in (None, ""):
                    chunks.append(
                        f"get_frontend_spans.trace:{trace_id[:8]}.span:{artifact_id}.tag.{key}: {value}"
                    )
    return chunks


def _flatten(obj, prefix: str = "") -> list[str]:
    """Recursively extract string leaf values from a nested JSON object."""
    if isinstance(obj, str):
        return [f"{prefix}: {obj}"] if obj.strip() else []
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out.extend(_flatten(v, prefix=f"{prefix}.{k}"))
        return out
    if isinstance(obj, list):
        out = []
        for i, v in enumerate(obj):
            out.extend(_flatten(v, prefix=f"{prefix}[{i}]"))
        return out
    return [f"{prefix}: {obj}"] if obj is not None else []


def _parse_submission(text: str) -> dict | None:
    """
    Extract first JSON object from model response using brace-counting.

    The naive regex for flat JSON fails when the explanation field contains
    braces (e.g. 'error in {service} handler'). This approach finds the
    outermost balanced brace pair instead.
    """
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def run_baseline_retrieval(
    scenario_id: str,
    model_id: str,
    scenarios_dir: pathlib.Path = pathlib.Path("scenarios"),
    top_k: int = TOP_K,
) -> dict:
    """
    Run the baseline-retrieval baseline on one scenario.

    Args:
        scenario_id: e.g. "SCEN-005-cart-failure"
        model_id: LiteLLM model ID
        scenarios_dir: path to the scenarios root directory
        top_k: number of BM25-retrieved chunks to inject into the prompt

    Returns:
        dict with keys: baseline, query, retrieved_chunks, raw_response,
                        submission (dict or None), tool_calls (always [])
    """
    scenario_dir = scenarios_dir / scenario_id
    tool_cache_dir = scenario_dir / "tool_cache"

    if not tool_cache_dir.exists():
        return {
            "baseline": "baseline-retrieval",
            "error": f"tool_cache not found for {scenario_id}",
            "submission": None,
            "tool_calls": [],
        }

    # Load alert — strip scenario_id to avoid leaking the fault name via scenario slug
    alert_path = scenario_dir / "context" / "alert.json"
    alert: dict | None = None
    if alert_path.exists():
        try:
            raw = json.loads(alert_path.read_text())
            alert = {k: v for k, v in raw.items() if k != "scenario_id"}
        except Exception:
            pass
    query_text = (alert or {}).get("description", "CUJ failure error timeout")

    chunks = _extract_chunks(tool_cache_dir)
    if not chunks:
        return {
            "baseline": "baseline-retrieval",
            "error": "no evidence chunks found",
            "submission": None,
            "tool_calls": [],
        }

    # BM25 retrieval
    tokenized = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    query_tokens = query_text.lower().split()
    scores = bm25.get_scores(query_tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    retrieved = [chunks[i] for i in top_indices]

    # Single LLM call — system prompt matches the agent conditions (persona + services),
    # user prompt carries the alert framing + retrieved evidence.
    app = app_for_scenario(scenario_id)
    allowed_components = component_values(app) if app else ()
    allowed_types = root_cause_type_values()
    user_prompt = build_baseline_retrieval_prompt(
        alert=alert,
        evidence_chunks=retrieved,
        component_values=allowed_components,
        type_values=allowed_types,
        top_k=top_k,
    )
    system_prompt = build_baseline_retrieval_system_prompt()

    from harness.agent import MAX_TOKENS, _resolve_model_id

    resolved_id, extra_body = _resolve_model_id(model_id)
    model = LiteLLMModel(
        model_id=resolved_id,
        max_tokens=MAX_TOKENS,
        **({"extra_body": extra_body} if extra_body else {}),
    )
    from smolagents.models import ChatMessage

    response = model(
        [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]
    )
    response_text = response.content if hasattr(response, "content") else str(response)

    token_usage = None
    if hasattr(response, "token_usage") and response.token_usage is not None:
        tu = response.token_usage
        in_t = getattr(tu, "input_tokens", 0) or 0
        out_t = getattr(tu, "output_tokens", 0) or 0
        token_usage = {"input_tokens": in_t, "output_tokens": out_t, "total_tokens": in_t + out_t}

    submission = _parse_submission(response_text)

    return {
        "baseline": "baseline-retrieval",
        "query": query_text,
        "retrieved_chunks": retrieved,
        "raw_response": response_text,
        "submission": submission,
        "token_usage": token_usage,
        "tool_calls": [],
    }
