"""
All tests use tmp_path fixtures to write minimal ground_truth JSON.
This avoids depending on specific scenario dirs existing on disk.
"""

import json
import pathlib

import pytest

import harness.score as score_module
from harness.schemas import RootCauseSubmission
from harness.score import score_run


def _write_gt(
    tmp_path: pathlib.Path, root_cause: dict | None, mandatory: list[str], acceptable: list[str]
) -> pathlib.Path:
    gt = tmp_path / "ground_truth"
    gt.mkdir()
    (gt / "root_cause.json").write_text(
        json.dumps(
            {
                "root_cause": root_cause,
                "evidence_ids": [],
            }
        )
    )
    (gt / "reference_trajectory.json").write_text(
        json.dumps(
            {
                "mandatory_steps": [{"tool": t, "reasoning": ""} for t in mandatory],
                "acceptable_exploration": acceptable,
                "distractors": [],
            }
        )
    )
    return gt


def _write_gt_with_evidence(
    tmp_path: pathlib.Path,
    root_cause: dict,
    evidence_ids: list[str],
) -> pathlib.Path:
    gt = tmp_path / "ground_truth"
    gt.mkdir()
    (gt / "root_cause.json").write_text(
        json.dumps(
            {
                "root_cause": root_cause,
                "evidence_ids": evidence_ids,
            }
        )
    )
    (gt / "reference_trajectory.json").write_text(
        json.dumps(
            {
                "mandatory_steps": [],
                "acceptable_exploration": [],
                "distractors": [],
            }
        )
    )
    return gt


@pytest.fixture(autouse=True)
def _patch_taxonomy(monkeypatch):
    monkeypatch.setattr(score_module, "app_for_scenario", lambda scenario_id: "otel-demo")
    monkeypatch.setattr(score_module, "canonicalize_component", lambda app, value: value)
    monkeypatch.setattr(score_module, "canonicalize_root_cause_type", lambda value: value)
    monkeypatch.setattr(score_module, "canonicalize_layer", lambda value: value)


def test_correct_submission_scores_true(tmp_path):
    gt = _write_gt(
        tmp_path,
        {
            "component": "paymentservice",
            "layer": "backend",
            "type": "service_error",
            "description": "",
        },
        ["view_screenshot", "get_recent_changes"],
        ["get_traces"],
    )
    submission = RootCauseSubmission(
        component="paymentservice",
        layer="backend",
        type="service_error",
        explanation="payment spans show errors",
    )
    score = score_run(
        scenario_id="SCEN-005",
        model_id="test-model",
        submission=submission,
        tool_calls=["view_screenshot", "get_recent_changes", "get_error_rate"],
        ground_truth_dir=gt,
    )
    assert score.submitted is True
    assert score.component_correct is True
    assert score.type_correct is True
    assert score.rc_correct is True


def test_wrong_component_scores_false(tmp_path):
    gt = _write_gt(
        tmp_path,
        {
            "component": "paymentservice",
            "layer": "backend",
            "type": "service_error",
            "description": "",
        },
        [],
        [],
    )
    submission = RootCauseSubmission(
        component="cartservice", layer="backend", type="service_error", explanation="wrong guess"
    )
    score = score_run(
        scenario_id="SCEN-005",
        model_id="test-model",
        submission=submission,
        tool_calls=["view_screenshot"],
        ground_truth_dir=gt,
    )
    assert score.component_correct is False
    assert score.rc_correct is False


def test_no_submission_marks_not_submitted(tmp_path):
    gt = _write_gt(
        tmp_path,
        None,
        ["view_screenshot", "get_recent_changes"],
        ["get_network_requests", "get_traces"],
    )
    score = score_run(
        scenario_id="SCEN-001",
        model_id="test-model",
        submission=None,
        tool_calls=["view_screenshot", "get_recent_changes"],
        ground_truth_dir=gt,
    )
    assert score.submitted is False
    assert score.rc_correct is None


def test_mandatory_coverage_partial(tmp_path):
    gt = _write_gt(
        tmp_path,
        None,
        ["view_screenshot", "get_recent_changes"],
        ["get_network_requests", "get_traces"],
    )
    score = score_run(
        scenario_id="SCEN-001",
        model_id="test-model",
        submission=None,
        tool_calls=["view_screenshot"],
        ground_truth_dir=gt,
    )
    assert score.mandatory_steps_covered == 1
    assert score.mandatory_steps_total == 2
    assert score.mandatory_coverage_rate == 0.5


def test_extra_steps_counted(tmp_path):
    # mandatory: view_screenshot, get_recent_changes; acceptable: get_network_requests, get_traces
    # get_error_rate is neither → extra
    gt = _write_gt(
        tmp_path,
        None,
        ["view_screenshot", "get_recent_changes"],
        ["get_network_requests", "get_traces"],
    )
    score = score_run(
        scenario_id="SCEN-001",
        model_id="test-model",
        submission=None,
        tool_calls=["view_screenshot", "get_recent_changes", "get_error_rate"],
        ground_truth_dir=gt,
    )
    assert score.extra_steps == 1


def test_evidence_recall_scored(tmp_path):
    gt = _write_gt_with_evidence(
        tmp_path,
        {
            "component": "paymentservice",
            "layer": "backend",
            "type": "service_error",
            "description": "",
        },
        ["trace:abc:def", "log:payment:0001"],
    )
    submission = RootCauseSubmission(
        component="paymentservice",
        layer="backend",
        type="service_error",
        explanation="payment failed",
        evidence_ids=["trace:abc:def"],
    )
    score = score_run("SCEN-005", "test-model", submission, [], gt)
    assert score.evidence_ids_recall == 0.5
    assert score.submitted_evidence_ids == ["trace:abc:def"]
