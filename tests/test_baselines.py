"""
Unit tests for agent-browser-only and baseline-retrieval baselines.
No LLM calls made.
"""

import pytest

from harness.baselines.baseline_retrieval import (
    _extract_chunks,
    _flatten_cuj_report,
    _flatten_frontend_spans,
    _parse_submission,
)
from harness.server import SCENARIOS_DIR
from harness.tools import BROWSER_TOOL_NAMES, make_browser_tools

HAVE_SCENARIOS = (SCENARIOS_DIR / "SCEN-001-baseline").exists()


@pytest.mark.skipif(
    not HAVE_SCENARIOS,
    reason="Restore the CUJBench corpus under scenarios/ or set CUJBENCH_SCENARIOS_DIR",
)
def test_make_browser_tools_returns_8_tools():
    # 7 browser/frontend tools + submit_root_cause
    # Dummy server URL — Tool objects are constructed without connecting
    tools = make_browser_tools("SCEN-001-baseline", "http://localhost:9999")
    assert len(tools) == 8
    tool_names = {t.name for t in tools}
    assert "submit_root_cause" in tool_names
    assert "get_cuj_report" in tool_names
    assert "get_browser_storage" in tool_names
    assert "get_frontend_spans" in tool_names
    assert tool_names == BROWSER_TOOL_NAMES | {"submit_root_cause"}


@pytest.mark.skipif(
    not HAVE_SCENARIOS,
    reason="Restore the CUJBench corpus under scenarios/ or set CUJBENCH_SCENARIOS_DIR",
)
def test_make_browser_tools_excludes_backend_tools():
    tools = make_browser_tools("SCEN-001-baseline", "http://localhost:9999")
    names = {t.name for t in tools}
    backend_tools = (
        "get_traces",
        "search_logs",
        "get_error_rate",
        "get_recent_changes",
        "get_service_topology",
    )
    for backend in backend_tools:
        assert backend not in names


@pytest.mark.skipif(
    not HAVE_SCENARIOS,
    reason="Restore the CUJBench corpus under scenarios/ or set CUJBENCH_SCENARIOS_DIR",
)
def test_b3_extract_chunks_finds_evidence():
    tool_cache = SCENARIOS_DIR / "SCEN-001-baseline" / "tool_cache"
    chunks = _extract_chunks(tool_cache)
    assert len(chunks) > 10


def test_b3_extract_chunks_empty_dir(tmp_path):
    chunks = _extract_chunks(tmp_path)
    assert chunks == []


def test_b3_flatten_cuj_report_curated_fields():
    chunks = _flatten_cuj_report(
        {
            "cuj_id": "checkout",
            "test_title": "checkout flow fails",
            "passed": False,
            "retry_count": 1,
            "stats": {"unexpected": 1},
            "error": {"message": "Assertion failed", "location": "test.py:42"},
            "attempts": [{"index": 0, "status": "failed", "duration_ms": 1234}],
        }
    )
    assert any("get_cuj_report.cuj_id: checkout" == c for c in chunks)
    assert any("get_cuj_report.stats.unexpected: 1" == c for c in chunks)
    assert any("get_cuj_report.attempt_0.status: failed" == c for c in chunks)


def test_b3_flatten_frontend_spans_curates_signal():
    chunks = _flatten_frontend_spans(
        {
            "count": 1,
            "traces": {
                "abc123def456": {
                    "spans": {
                        "browser:abc123de:span0001": {
                            "operationName": "checkout:cart-updated",
                            "duration": 12,
                            "tags": [{"key": "error", "value": True}],
                        }
                    }
                }
            },
        }
    )
    assert any("get_frontend_spans.count: 1" == c for c in chunks)
    assert any("checkout:cart-updated" in c for c in chunks)
    assert any("tag.error: True" in c for c in chunks)


def test_b3_parse_submission_valid_json():
    text = (
        'The root cause is: {"component": "paymentservice", "layer": "backend", '
        '"type": "service_error", "explanation": "spans show errors", '
        '"evidence_ids": ["trace:abc:def"]}'
    )
    result = _parse_submission(text)
    assert result is not None
    assert result["component"] == "paymentservice"
    assert result["type"] == "service_error"
    assert result["evidence_ids"] == ["trace:abc:def"]


def test_b3_parse_submission_no_json():
    result = _parse_submission("I cannot determine the root cause.")
    assert result is None


def test_b3_parse_submission_malformed_json():
    result = _parse_submission("Result: {broken json here}")
    assert result is None


def test_b3_parse_submission_braces_in_explanation():
    # Regression: naive [^{}]+ regex would fail on this
    text = (
        '{"component": "paymentservice", "layer": "backend", "type": "service_error", '
        '"explanation": "error in {grpc} handler", "evidence_ids": []}'
    )
    result = _parse_submission(text)
    assert result is not None
    assert result["explanation"] == "error in {grpc} handler"
