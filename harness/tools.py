"""
smolagents Tool subclasses wrapping the CUJBench tool server.

Usage:
    tools = make_tools("SCEN-005-cart-failure", "http://localhost:8765")
    agent = make_agent(model_id, tools)

    # B2 browser-only subset
    browser_tools = make_browser_tools("SCEN-005-cart-failure", "http://localhost:8765")
"""

from __future__ import annotations

import base64
import json
from io import BytesIO

import httpx
import PIL.Image
from smolagents import Tool

from harness.root_cause_taxonomy import (
    app_for_scenario,
    component_values,
    root_cause_type_values,
)


def _get(server_url: str, path: str, **params) -> dict:
    r = httpx.get(f"{server_url}{path}", params=params, timeout=10.0)
    r.raise_for_status()
    return r.json()


def _to_int(value) -> int | None:
    """Safely coerce a model-supplied value to int, returning None on failure.

    Models sometimes pass integers as quoted strings (e.g. '"10"' or '10')
    or empty strings.  FastAPI rejects these with 422, so we normalise here
    before including the value in query params.
    """
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


class ViewScreenshotTool(Tool):
    name = "view_screenshot"
    description = (
        "Returns a screenshot of the browser taken at a specific step of the CUJ session. "
        "Use step='1' (default) for the initial state, or higher step numbers if available. "
        "Use this to see the visible failure state, error messages, and UI anomalies."
    )
    inputs = {
        "step": {
            "type": "string",
            "description": "Step number to retrieve (e.g. '1', '2'). Defaults to '1'.",
            "nullable": True,
        }
    }
    output_type = "image"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self, step: str | None = None) -> PIL.Image.Image:
        data = _get(self._server_url, "/tools/view_screenshot", scenario_id=self._scenario_id)
        steps = data["steps"]
        key = step if step and step in steps else sorted(steps.keys())[0]
        img_bytes = base64.b64decode(steps[key])
        return PIL.Image.open(BytesIO(img_bytes))


class GetRecentChangesTool(Tool):
    name = "get_recent_changes"
    description = (
        "Returns recent deployment and configuration changes made to services "
        "in the time window before the failure. "
        "Use to identify which services were recently modified and correlate "
        "with observed errors in traces and logs."
    )
    inputs: dict = {}
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self) -> str:
        return json.dumps(
            _get(self._server_url, "/tools/get_recent_changes", scenario_id=self._scenario_id)
        )


class GetErrorRateTool(Tool):
    name = "get_error_rate"
    description = (
        "Returns Prometheus span metrics for all services: call counts broken down by "
        "status_code (STATUS_CODE_ERROR vs STATUS_CODE_OK). Use to quantify error rates."
    )
    inputs: dict = {}
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self) -> str:
        return json.dumps(
            _get(self._server_url, "/tools/get_error_rate", scenario_id=self._scenario_id)
        )


class GetNetworkRequestsTool(Tool):
    name = "get_network_requests"
    description = (
        "Returns the browser HAR (HTTP Archive) for the CUJ session. "
        "Each entry has method, url, status, elapsed time (ms), and response body preview. "
        "Evidence IDs are har:req_{NNNN}. Use to find failing HTTP requests. "
        "Use status_min='400' to see only error responses. Use url= to filter by URL substring. "
        "Use limit= and offset= to paginate: the response includes 'total' (total matching entries) "
        "and 'offset' (current page start) so you can fetch the next page with offset=offset+limit."
    )
    inputs = {
        "status_min": {
            "type": "string",
            "description": "Only return entries with response status >= this value. Pass as a numeric string, e.g. '400' for errors, '500' for server errors. Optional.",
            "nullable": True,
        },
        "url": {
            "type": "string",
            "description": "Filter entries by URL substring. Optional.",
            "nullable": True,
        },
        "limit": {
            "type": "integer",
            "description": "Max number of entries per page. Optional.",
            "nullable": True,
        },
        "offset": {
            "type": "integer",
            "description": "Number of entries to skip (for pagination). Defaults to 0.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(
        self,
        status_min: str | None = None,
        url: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> str:
        params: dict = {"scenario_id": self._scenario_id}
        v = _to_int(status_min)
        if v is not None:
            params["status_min"] = v
        if url:
            params["url"] = url
        v = _to_int(limit)
        if v is not None:
            params["limit"] = v
        v = _to_int(offset)
        if v is not None:
            params["offset"] = v
        return json.dumps(_get(self._server_url, "/tools/get_network_requests", **params))


class GetTracesTool(Tool):
    name = "get_traces"
    description = (
        "Returns Jaeger distributed traces for the CUJ session. "
        "Each trace shows the full span tree with durations, status codes, and tags. "
        "Evidence IDs are trace:{traceID8}:{spanID8}. Use to trace errors through services. "
        "Use service= to focus on a specific service. Use errors_only='true' to see only error traces. "
        "Use limit= and offset= to paginate: the response includes 'total' (total matching traces) "
        "and 'offset' (current page start) so you can fetch the next page with offset=offset+limit."
    )
    inputs = {
        "service": {
            "type": "string",
            "description": "Only return traces containing spans from this service (substring match, e.g. 'checkout', 'payment'). Optional.",
            "nullable": True,
        },
        "errors_only": {
            "type": "string",
            "description": "Pass 'true' to only return traces containing at least one error span (otel.status_code=ERROR). Optional.",
            "nullable": True,
        },
        "limit": {
            "type": "integer",
            "description": "Max number of traces per page. Optional.",
            "nullable": True,
        },
        "offset": {
            "type": "integer",
            "description": "Number of traces to skip (for pagination). Defaults to 0.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(
        self,
        service: str | None = None,
        errors_only: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> str:
        params: dict = {"scenario_id": self._scenario_id}
        if service:
            params["service"] = service
        if errors_only and str(errors_only).lower() not in ("false", "0", "no", ""):
            params["errors_only"] = "true"
        v = _to_int(limit)
        if v is not None:
            params["limit"] = v
        v = _to_int(offset)
        if v is not None:
            params["offset"] = v
        return json.dumps(_get(self._server_url, "/tools/get_traces", **params))


class SearchLogsTool(Tool):
    name = "search_logs"
    description = (
        "Search OpenSearch logs. Returns log entries matching the optional filters. "
        "Use service= to filter by service name (substring). "
        "Use keyword= to filter by content in the log body. "
        "Use limit= and offset= to paginate: the response includes 'total' (total matching entries) "
        "and 'offset' (current page start) so you can fetch the next page with offset=offset+limit."
    )
    inputs = {
        "service": {
            "type": "string",
            "description": "Service name filter (substring, optional)",
            "nullable": True,
        },
        "keyword": {
            "type": "string",
            "description": "Keyword filter on log body (optional)",
            "nullable": True,
        },
        "limit": {
            "type": "integer",
            "description": "Max number of log entries per page. Optional.",
            "nullable": True,
        },
        "offset": {
            "type": "integer",
            "description": "Number of entries to skip (for pagination). Defaults to 0.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(
        self,
        service: str | None = None,
        keyword: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> str:
        params: dict = {"scenario_id": self._scenario_id}
        if service:
            params["service"] = service
        if keyword:
            params["keyword"] = keyword
        v = _to_int(limit)
        if v is not None:
            params["limit"] = v
        v = _to_int(offset)
        if v is not None:
            params["offset"] = v
        return json.dumps(_get(self._server_url, "/tools/search_logs", **params))


class GetDomSnapshotTool(Tool):
    name = "get_dom_snapshot"
    description = (
        "Returns the Playwright DOM/accessibility snapshot of the browser at the time of the incident. "
        "Use to read on-screen text content, AI responses, error messages, or missing UI elements."
    )
    inputs: dict = {}
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self) -> str:
        return json.dumps(
            _get(self._server_url, "/tools/get_dom_snapshot", scenario_id=self._scenario_id)
        )


class GetServiceTopologyTool(Tool):
    name = "get_service_topology"
    description = (
        "Returns the service topology: list of all services with their type/language, "
        "and a call_graph showing which service calls which. "
        "Use to understand upstream/downstream dependencies."
    )
    inputs: dict = {}
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self) -> str:
        return json.dumps(
            _get(self._server_url, "/tools/get_service_topology", scenario_id=self._scenario_id)
        )


class GetBrowserConsoleTool(Tool):
    name = "get_browser_console"
    description = (
        "Returns browser console logs (errors, warnings, info) recorded during the CUJ session. "
        "Use to find JavaScript errors or failed resource loads. "
        "Use level='error' or level='warning' to focus on the most important messages."
    )
    inputs = {
        "level": {
            "type": "string",
            "description": "Optional console message type filter: error, warning, info, log, or debug.",
            "nullable": True,
        }
    }
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self, level: str | None = None) -> str:
        params: dict = {"scenario_id": self._scenario_id}
        if level:
            params["level"] = level
        return json.dumps(_get(self._server_url, "/tools/get_browser_console", **params))


class GetBrowserStorageTool(Tool):
    name = "get_browser_storage"
    description = (
        "Returns browser storage state (localStorage, sessionStorage, cookies) "
        "captured at each step of the CUJ session. "
        "Use to identify cart/session persistence issues, stale storage keys, "
        "or storage state that changed unexpectedly between steps. "
        "Compare step '1' through the last step to trace state changes. "
        "Use storage_type='localStorage', 'sessionStorage', or 'cookies' to narrow the output."
    )
    inputs = {
        "storage_type": {
            "type": "string",
            "description": "Optional storage namespace filter: localStorage, sessionStorage, or cookies.",
            "nullable": True,
        }
    }
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self, storage_type: str | None = None) -> str:
        params: dict = {"scenario_id": self._scenario_id}
        if storage_type:
            params["storage_type"] = storage_type
        return json.dumps(_get(self._server_url, "/tools/get_browser_storage", **params))


class GetCujReportTool(Tool):
    name = "get_cuj_report"
    description = (
        "Returns the structured Playwright CUJ test report: overall pass/fail, "
        "the exact assertion that failed (with the failing code snippet and file location), "
        "and the total test duration. "
        "Use this first to understand at which step the user-facing flow broke down."
    )
    inputs: dict = {}
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self) -> str:
        return json.dumps(
            _get(self._server_url, "/tools/get_cuj_report", scenario_id=self._scenario_id)
        )


class GetFrontendSpansTool(Tool):
    name = "get_frontend_spans"
    description = (
        "Returns browser-side OpenTelemetry spans captured during the CUJ session. "
        "Includes document load, fetch/XHR calls, and DOM custom event handler invocations "
        "for checkout:cart-updated and explore:store-selected. "
        "Use to identify whether a custom event listener fired after a dispatch. "
        "Evidence IDs are browser:{traceID8}:{spanID8}. "
        "Compare with get_browser_console event_dispatch entries to diagnose "
        "event contract drift (dispatch with no matching listener span). "
        "Use limit= and offset= to paginate large trace sets."
    )
    inputs = {
        "limit": {
            "type": "integer",
            "description": "Max number of traces per page. Optional.",
            "nullable": True,
        },
        "offset": {
            "type": "integer",
            "description": "Number of traces to skip (for pagination). Defaults to 0.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, scenario_id: str, server_url: str):
        super().__init__()
        self._scenario_id = scenario_id
        self._server_url = server_url

    def forward(self, limit: int | None = None, offset: int | None = None) -> str:
        params: dict = {"scenario_id": self._scenario_id}
        v = _to_int(limit)
        if v is not None:
            params["limit"] = v
        v = _to_int(offset)
        if v is not None:
            params["offset"] = v
        return json.dumps(_get(self._server_url, "/tools/get_frontend_spans", **params))


class SubmitRootCauseTool(Tool):
    """Local tool — no HTTP call. Records the agent's diagnosis."""

    name = "submit_root_cause"
    description = (
        "Submit your final root cause diagnosis. "
        "You MUST call this tool before calling final_answer(). "
        "Never call final_answer() without first calling submit_root_cause(). "
        "Call this once you have identified the most likely root cause, even if not 100% certain. "
        "You must specify the component, the layer (backend/infrastructure/frontend), "
        "the fault type, a brief explanation, and the evidence IDs that support your diagnosis. "
        "Evidence IDs appear in tool responses as prefixed identifiers such as "
        "'har:req_0042', 'log:frontend:0123', 'trace:abc12345:def67890', "
        "'console:0011', or 'change:paymentservice:0001'. "
        "Cite the IDs of the specific artifacts that most directly prove the root cause. "
        "After calling this, call final_answer(answer='<one sentence summary>') to conclude."
    )
    inputs = {
        "component": {
            "type": "string",
            "description": "The faulty component (e.g. 'paymentservice', 'kafka')",
        },
        "layer": {"type": "string", "description": "'backend', 'infrastructure', or 'frontend'"},
        "type": {
            "type": "string",
            "description": "Fault type (e.g. 'service_error', 'latency', 'compound', 'semantic_error')",
        },
        "explanation": {"type": "string", "description": "Your reasoning (1-3 sentences)"},
        "evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "List of evidence artifact IDs that directly support this diagnosis (e.g. ['har:req_0042', 'log:frontend:0123']). Cite only the IDs that contain the key proof.",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, scenario_id: str):
        super().__init__()
        self._submission: dict | None = None
        app = app_for_scenario(scenario_id)
        component_hint = "unknown"
        if app:
            component_hint = ", ".join(component_values(app))
        type_hint = ", ".join(root_cause_type_values())
        self.description = (
            f"{self.description} "
            f"For this scenario, use one of these exact component values for app '{app}': "
            f"{component_hint}. "
            f"Use one of these exact type values: {type_hint}. "
            "Use the exact enum spelling in your submission."
        )
        self.inputs = {
            "component": {
                "type": "string",
                "description": (
                    f"Primary faulty component for app '{app}'. "
                    f"Use one exact value from: {component_hint}."
                ),
            },
            "layer": {
                "type": "string",
                "description": "Use exactly one of: backend, infrastructure, frontend.",
            },
            "type": {
                "type": "string",
                "description": f"Fault type. Use one exact value from: {type_hint}.",
            },
            "explanation": {"type": "string", "description": "Your reasoning (1-3 sentences)"},
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of evidence artifact IDs that directly support this diagnosis (e.g. ['har:req_0042', 'log:frontend:0123']). Cite only the IDs that contain the key proof.",
                "nullable": True,
            },
        }

    def forward(
        self,
        component: str,
        layer: str,
        type: str,
        explanation: str,
        evidence_ids: list[str] | None = None,
    ) -> str:
        self._submission = {
            "component": component,
            "layer": layer,
            "type": type,
            "explanation": explanation,
            "evidence_ids": evidence_ids or [],
        }
        return "Root cause recorded. Call final_answer() to conclude the session."


# Browser-side tool names (used by B2 baseline)
BROWSER_TOOL_NAMES: set[str] = {
    "view_screenshot",
    "get_network_requests",
    "get_dom_snapshot",
    "get_browser_console",
    "get_cuj_report",
    "get_browser_storage",
    "get_frontend_spans",
}


def make_tools(scenario_id: str, server_url: str) -> list[Tool]:
    """Return all 13 tools bound to a specific scenario (B4 full fleet)."""
    return [
        GetCujReportTool(scenario_id, server_url),
        ViewScreenshotTool(scenario_id, server_url),
        GetRecentChangesTool(scenario_id, server_url),
        GetErrorRateTool(scenario_id, server_url),
        GetNetworkRequestsTool(scenario_id, server_url),
        GetTracesTool(scenario_id, server_url),
        SearchLogsTool(scenario_id, server_url),
        GetDomSnapshotTool(scenario_id, server_url),
        GetServiceTopologyTool(scenario_id, server_url),
        GetBrowserConsoleTool(scenario_id, server_url),
        GetBrowserStorageTool(scenario_id, server_url),
        GetFrontendSpansTool(scenario_id, server_url),
        SubmitRootCauseTool(scenario_id),
    ]


def make_browser_tools(scenario_id: str, server_url: str) -> list[Tool]:
    """Return only browser-side tools + submit_root_cause (B2 baseline).

    B2 includes all browser/frontend evidence tools. Backend tools are omitted
    instead of exposing masked responses; apps without signal for a given
    browser tool should return a valid empty/stub cache entry.
    """
    all_tools = make_tools(scenario_id, server_url)
    return [
        t for t in all_tools if t.name in BROWSER_TOOL_NAMES or isinstance(t, SubmitRootCauseTool)
    ]
