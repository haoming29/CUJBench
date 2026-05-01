import base64

import pytest
from fastapi.testclient import TestClient

from harness.server import SCENARIOS_DIR, app

client = TestClient(app)
SCEN = "SCEN-001-baseline"
HAVE_SCENARIOS = (SCENARIOS_DIR / SCEN).exists()

pytestmark = pytest.mark.skipif(
    not HAVE_SCENARIOS,
    reason="Restore the CUJBench corpus under scenarios/ or set CUJBENCH_SCENARIOS_DIR",
)


def test_health():
    assert client.get("/health").status_code == 200


def test_get_recent_changes_returns_recent_deployments():
    r = client.get("/tools/get_recent_changes", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "recent_deployments" in r.json()


def test_view_screenshot_returns_base64():
    r = client.get("/tools/view_screenshot", params={"scenario_id": SCEN})
    assert r.status_code == 200
    data = r.json()
    assert "steps" in data
    assert "1" in data["steps"]
    # valid base64
    base64.b64decode(data["steps"]["1"])


def test_get_error_rate():
    r = client.get("/tools/get_error_rate", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "metrics" in r.json()


def test_get_network_requests():
    r = client.get("/tools/get_network_requests", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "entries" in r.json()


def test_get_traces():
    r = client.get("/tools/get_traces", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "traces" in r.json()


def test_search_logs_no_filter():
    r = client.get("/tools/search_logs", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "entries" in r.json()


def test_search_logs_service_filter():
    r = client.get("/tools/search_logs", params={"scenario_id": SCEN, "service": "frontend-proxy"})
    assert r.status_code == 200
    entries = r.json()["entries"]
    for entry in entries.values():
        assert "frontend" in str(entry).lower()


def test_get_dom_snapshot():
    r = client.get("/tools/get_dom_snapshot", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "snapshot" in r.json()


def test_get_service_topology():
    r = client.get("/tools/get_service_topology", params={"scenario_id": SCEN})
    assert r.status_code == 200
    data = r.json()
    assert "services" in data
    assert "call_graph" in data


def test_get_browser_console():
    r = client.get("/tools/get_browser_console", params={"scenario_id": SCEN})
    assert r.status_code == 200
    assert "entries" in r.json()


def test_get_browser_console_level_filter():
    r = client.get(
        "/tools/get_browser_console",
        params={"scenario_id": "SCEN-113-ts-checkout-fragment-500", "level": "error"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "entries" in data
    for entry in data["entries"].values():
        assert entry["messageType"] == "error"


def test_get_browser_storage_missing():
    """Scenario with no storage files should return empty steps with a note."""
    r = client.get("/tools/get_browser_storage", params={"scenario_id": "SCEN-001-baseline"})
    assert r.status_code == 200
    data = r.json()
    assert "steps" in data


def test_get_browser_storage_type_filter():
    r = client.get(
        "/tools/get_browser_storage",
        params={"scenario_id": "SCEN-113-ts-checkout-fragment-500", "storage_type": "cookies"},
    )
    assert r.status_code == 200
    data = r.json()
    assert "steps" in data
    for snapshot in data["steps"].values():
        assert set(snapshot.keys()) == {"cookies"}


def test_get_frontend_spans_pagination():
    r = client.get(
        "/tools/get_frontend_spans",
        params={"scenario_id": "SCEN-113-ts-checkout-fragment-500", "limit": 5, "offset": 2},
    )
    assert r.status_code == 200
    data = r.json()
    assert "traces" in data
    assert data["count"] <= 5
    assert data["offset"] == 2
    assert data["total"] >= data["count"]


def test_unknown_scenario_returns_404():
    r = client.get("/tools/get_recent_changes", params={"scenario_id": "SCEN-999-fake"})
    assert r.status_code == 404
