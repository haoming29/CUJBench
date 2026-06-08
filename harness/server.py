"""
CUJBench Tool Server — serves pre-captured tool_cache data per scenario.
Zero live connections; fully reproducible.

Usage:
    uvicorn harness.server:app --port 8765
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import subprocess

from fastapi import FastAPI, HTTPException, Query


def _find_scenarios_dir() -> pathlib.Path:
    """
    Resolve scenarios/ directory with fallback chain:
    1. CUJBENCH_SCENARIOS_DIR env var (explicit override)
    2. <git-common-dir>/../scenarios (works from git worktrees too)
    3. <repo-root>/scenarios (relative to this file's location)
    """
    if env := os.environ.get("CUJBENCH_SCENARIOS_DIR"):
        return pathlib.Path(env)
    try:
        common_dir = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=pathlib.Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        candidate = pathlib.Path(common_dir).parent / "scenarios"
        if candidate.exists():
            return candidate
    except Exception:
        pass
    return pathlib.Path(__file__).parent.parent / "scenarios"


SCENARIOS_DIR = _find_scenarios_dir()
app = FastAPI(title="CUJBench Tool Server", version="1.0.0")


def _scenario_dir(scenario_id: str) -> pathlib.Path:
    d = SCENARIOS_DIR / scenario_id
    if not d.exists():
        raise HTTPException(404, f"Scenario '{scenario_id}' not found")
    return d


def _read_cache(scenario_id: str, tool: str) -> dict:
    p = _scenario_dir(scenario_id) / "tool_cache" / f"{tool}.json"
    if not p.exists():
        raise HTTPException(404, f"tool_cache/{tool}.json missing for {scenario_id}")
    return json.loads(p.read_text())


def _paginate_mapping(entries: dict, limit: int | None, offset: int, *, hint: str = "") -> dict:
    total = len(entries)
    items = list(entries.items())[offset:]
    if limit is not None:
        items = items[:limit]
    return {
        "entries": dict(items),
        "count": len(items),
        "total": total,
        "offset": offset,
        "hint": hint,
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/tools/view_screenshot")
def view_screenshot(scenario_id: str = Query(...)) -> dict:
    meta = _read_cache(scenario_id, "view_screenshot")
    sid_dir = _scenario_dir(scenario_id)
    steps_b64 = {}
    for step, rel_path in meta["steps"].items():
        img_path = sid_dir / rel_path
        if not img_path.exists():
            raise HTTPException(404, f"Screenshot not found: {rel_path}")
        steps_b64[step] = base64.b64encode(img_path.read_bytes()).decode()
    return {"steps": steps_b64, "total_steps": meta["total_steps"]}


@app.get("/tools/get_recent_changes")
def get_recent_changes(scenario_id: str = Query(...)) -> dict:
    return _read_cache(scenario_id, "get_recent_changes")


@app.get("/tools/get_error_rate")
def get_error_rate(scenario_id: str = Query(...)) -> dict:
    return _read_cache(scenario_id, "get_error_rate")


@app.get("/tools/get_network_requests")
def get_network_requests(
    scenario_id: str = Query(...),
    status_min: int | None = Query(
        None, description="Only entries with response status >= this (e.g. 400 for errors)"
    ),
    url: str | None = Query(None, description="Filter by URL substring"),
    limit: int | None = Query(None, description="Max number of entries per page"),
    offset: int = Query(0, description="Number of entries to skip (for pagination)"),
) -> dict:
    data = _read_cache(scenario_id, "get_network_requests")
    entries = data.get("entries", {})
    if status_min is not None or url:
        filtered = {}
        for eid, entry in entries.items():
            if status_min is not None and entry.get("response", {}).get("status", 0) < status_min:
                continue
            if url and url.lower() not in entry.get("request", {}).get("url", "").lower():
                continue
            filtered[eid] = entry
        entries = filtered
    return _paginate_mapping(entries, limit, offset, hint=data.get("hint", ""))


@app.get("/tools/get_traces")
def get_traces(
    scenario_id: str = Query(...),
    service: str | None = Query(
        None, description="Only traces containing spans from this service (substring match)"
    ),
    errors_only: bool = Query(
        False, description="Only return traces that contain at least one error span"
    ),
    limit: int | None = Query(None, description="Max number of traces per page"),
    offset: int = Query(0, description="Number of traces to skip (for pagination)"),
) -> dict:
    data = _read_cache(scenario_id, "get_traces")
    traces = data.get("traces", {})
    hint = data.get("hint", "")
    if service or errors_only:
        filtered = {}
        for tid, trace in traces.items():
            processes = trace.get("processes", {})
            spans = trace.get("spans", {})
            # service filter: any process in this trace matches?
            if service:
                svc_names = [p.get("serviceName", "") for p in processes.values()]
                if not any(service.lower() in s.lower() for s in svc_names):
                    continue
            # errors_only: any span has otel.status_code=ERROR?
            if errors_only:
                has_error = any(
                    any(
                        t.get("key") == "otel.status_code" and t.get("value") == "ERROR"
                        for t in span.get("tags", [])
                    )
                    for span in spans.values()
                )
                if not has_error:
                    continue
            filtered[tid] = trace
        if not filtered and service:
            # No match — tell the model which service names actually exist
            all_services = sorted(
                {
                    p.get("serviceName", "")
                    for t in traces.values()
                    for p in t.get("processes", {}).values()
                    if p.get("serviceName")
                }
            )
            hint = f"No traces matched service={repr(service)}. Available services: {all_services}"
        traces = filtered
    total = len(traces)
    items = list(traces.items())[offset:]
    if limit is not None:
        items = items[:limit]
    return {
        "traces": dict(items),
        "count": len(items),
        "total": total,
        "offset": offset,
        "hint": hint,
    }


@app.get("/tools/search_logs")
def search_logs(
    scenario_id: str = Query(...),
    service: str | None = Query(None, description="Filter by service name (substring match)"),
    keyword: str | None = Query(None, description="Filter by keyword in log body"),
    limit: int | None = Query(None, description="Max number of log entries per page"),
    offset: int = Query(0, description="Number of entries to skip (for pagination)"),
) -> dict:
    data = _read_cache(scenario_id, "search_logs")
    entries = data.get("entries", {})
    if service or keyword:
        filtered = {}
        for eid, entry in entries.items():
            entry_str = json.dumps(entry).lower()
            if service and service.lower() not in entry_str:
                continue
            if keyword and keyword.lower() not in entry_str:
                continue
            filtered[eid] = entry
        entries = filtered
    return _paginate_mapping(entries, limit, offset, hint=data.get("hint", ""))


@app.get("/tools/get_dom_snapshot")
def get_dom_snapshot(scenario_id: str = Query(...)) -> dict:
    return _read_cache(scenario_id, "get_dom_snapshot")


@app.get("/tools/get_service_topology")
def get_service_topology(scenario_id: str = Query(...)) -> dict:
    return _read_cache(scenario_id, "get_service_topology")


@app.get("/tools/get_browser_console")
def get_browser_console(
    scenario_id: str = Query(...),
    level: str | None = Query(
        None, description="Filter by console message type: error, warning, info, log, debug"
    ),
) -> dict:
    data = _read_cache(scenario_id, "get_browser_console")
    entries = data.get("entries", {})
    if level:
        level_aliases = {
            "err": "error",
            "warn": "warning",
            "warning": "warning",
            "error": "error",
            "info": "info",
            "log": "log",
            "debug": "debug",
        }
        wanted = level_aliases.get(level.lower(), level.lower())
        entries = {
            eid: entry
            for eid, entry in entries.items()
            if str(entry.get("messageType", "")).lower() == wanted
        }
    return {
        "entries": entries,
        "count": len(entries),
        "total": data.get("count", len(data.get("entries", {}))),
        "hint": data.get("note")
        or "Filter by level to focus on error, warning, or info console events",
    }


@app.get("/tools/get_browser_storage")
def get_browser_storage(
    scenario_id: str = Query(...),
    storage_type: str | None = Query(
        None,
        description="Filter to one storage namespace: localStorage, sessionStorage, or cookies",
    ),
) -> dict:
    data = _read_cache(scenario_id, "get_browser_storage")
    steps = data.get("steps", {})
    if storage_type:
        storage_aliases = {
            "local": "localStorage",
            "localstorage": "localStorage",
            "session": "sessionStorage",
            "sessionstorage": "sessionStorage",
            "cookie": "cookies",
            "cookies": "cookies",
        }
        key = storage_aliases.get(storage_type.lower(), storage_type)
        steps = {
            step: {key: snapshot.get(key, [] if key == "cookies" else {})}
            for step, snapshot in steps.items()
        }
    return {
        "steps": steps,
        "total_steps": data.get("total_steps", len(steps)),
        "hint": data.get("hint", ""),
    }


@app.get("/tools/get_frontend_spans")
def get_frontend_spans(
    scenario_id: str = Query(...),
    limit: int | None = Query(None, description="Max number of traces per page"),
    offset: int = Query(0, description="Number of traces to skip (for pagination)"),
) -> dict:
    data = _read_cache(scenario_id, "get_frontend_spans")
    traces = data.get("traces", {})
    total = len(traces)
    items = list(traces.items())[offset:]
    if limit is not None:
        items = items[:limit]
    return {
        "traces": dict(items),
        "count": len(items),
        "total": total,
        "offset": offset,
        "hint": data.get("hint", ""),
        **({"error": data["error"]} if "error" in data else {}),
        **({"note": data["note"]} if "note" in data else {}),
    }


@app.get("/tools/get_cuj_report")
def get_cuj_report(scenario_id: str = Query(...)) -> dict:
    return _read_cache(scenario_id, "get_cuj_report")
