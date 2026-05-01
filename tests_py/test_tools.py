import threading
import time

import httpx
import pytest
import uvicorn

from harness.server import SCENARIOS_DIR, app
from harness.tools import BROWSER_TOOL_NAMES, SubmitRootCauseTool, make_browser_tools, make_tools

SERVER_URL = "http://127.0.0.1:8766"
HAVE_SCENARIOS = (SCENARIOS_DIR / "SCEN-001-baseline").exists()

pytestmark = pytest.mark.skipif(
    not HAVE_SCENARIOS,
    reason="Restore the CUJBench corpus under scenarios/ or set CUJBENCH_SCENARIOS_DIR",
)


@pytest.fixture(scope="module", autouse=True)
def server():
    """Start the tool server in a background thread for the module."""
    config = uvicorn.Config(app, host="127.0.0.1", port=8766, log_level="warning")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(20):
        try:
            if httpx.get(f"{SERVER_URL}/health").status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.1)
    yield


def test_make_tools_returns_13_tools():
    tools = make_tools("SCEN-001-baseline", SERVER_URL)
    assert len(tools) == 13
    assert "get_cuj_report" in {t.name for t in tools}
    assert "get_browser_storage" in {t.name for t in tools}
    assert "get_frontend_spans" in {t.name for t in tools}


def test_get_recent_changes_tool():
    tools = make_tools("SCEN-001-baseline", SERVER_URL)
    tool = next(t for t in tools if t.name == "get_recent_changes")
    result = tool.forward()
    assert "recent_deployments" in result


def test_view_screenshot_tool_returns_image():
    tools = make_tools("SCEN-001-baseline", SERVER_URL)
    tool = next(t for t in tools if t.name == "view_screenshot")
    result = tool.forward()
    assert result.size[0] > 0
    assert result.size[1] > 0


def test_submit_root_cause_tool_stores_submission():
    submit_tool = SubmitRootCauseTool("SCEN-001-baseline")
    assert submit_tool._submission is None
    submit_tool.forward(
        component="paymentservice",
        layer="backend",
        type="service_error",
        explanation="spans show errors",
        evidence_ids=["trace:abc:def"],
    )
    assert submit_tool._submission["component"] == "paymentservice"
    assert submit_tool._submission["evidence_ids"] == ["trace:abc:def"]


def test_search_logs_tool_accepts_service_filter():
    tools = make_tools("SCEN-001-baseline", SERVER_URL)
    tool = next(t for t in tools if t.name == "search_logs")
    result = tool.forward(service="frontend-proxy")
    assert "entries" in result


def test_browser_console_tool_accepts_level_filter():
    tools = make_tools("SCEN-113-ts-checkout-fragment-500", SERVER_URL)
    tool = next(t for t in tools if t.name == "get_browser_console")
    result = tool.forward(level="error")
    assert "entries" in result


def test_browser_storage_tool_accepts_storage_type_filter():
    tools = make_tools("SCEN-113-ts-checkout-fragment-500", SERVER_URL)
    tool = next(t for t in tools if t.name == "get_browser_storage")
    result = tool.forward(storage_type="cookies")
    assert "steps" in result


def test_frontend_spans_tool_accepts_pagination():
    tools = make_tools("SCEN-113-ts-checkout-fragment-500", SERVER_URL)
    tool = next(t for t in tools if t.name == "get_frontend_spans")
    result = tool.forward(limit=5, offset=1)
    assert "traces" in result


def test_make_browser_tools_returns_8_tools():
    tools = make_browser_tools("SCEN-001-baseline", SERVER_URL)
    assert len(tools) == 8
    names = {t.name for t in tools}
    assert "submit_root_cause" in names
    assert "get_cuj_report" in names
    assert "get_browser_storage" in names
    assert "get_frontend_spans" in names
    assert names == BROWSER_TOOL_NAMES | {"submit_root_cause"}


def test_make_browser_tools_excludes_backend_tools():
    tools = make_browser_tools("SCEN-001-baseline", SERVER_URL)
    names = {t.name for t in tools}
    assert "get_traces" not in names
    assert "search_logs" not in names
    assert "get_error_rate" not in names
