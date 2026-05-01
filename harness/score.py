from __future__ import annotations

import json
import pathlib

from harness.root_cause_taxonomy import (
    app_for_scenario,
    canonicalize_component,
    canonicalize_layer,
    canonicalize_root_cause_type,
)
from harness.schemas import EvalScore, RootCauseSubmission


def _evidence_recall(cited: list[str], ground_truth: list[str]) -> float | None:
    """
    Compute recall of cited evidence IDs against ground truth.

    Returns the fraction of ground truth IDs that appear in the cited list,
    or None if the ground truth has no evidence IDs (metric not applicable).
    """
    if not ground_truth:
        return None
    cited_set = set(cited)
    return len(cited_set & set(ground_truth)) / len(ground_truth)


def _canonical_match(left: str | None, right: str | None) -> bool:
    return left is not None and right is not None and left == right


def score_run(
    scenario_id: str,
    model_id: str,
    submission: RootCauseSubmission | None,
    tool_calls: list[str],
    ground_truth_dir: pathlib.Path,
) -> EvalScore:
    """
    Compare the agent's submission and tool call sequence against ground truth.

    Args:
        scenario_id: e.g. "SCEN-005-cart-failure"
        model_id: e.g. "anthropic/claude-3-5-sonnet-20241022"
        submission: the agent's RootCauseSubmission, or None if it never called submit
        tool_calls: ordered list of tool names the agent called (excluding submit_root_cause)
        ground_truth_dir: path to scenarios/{sid}/ground_truth/
    """
    gt_data = json.loads((ground_truth_dir / "root_cause.json").read_text())
    rc_gt = gt_data["root_cause"]
    gt_evidence_ids: list[str] = gt_data.get("evidence_ids", [])

    traj_gt = json.loads((ground_truth_dir / "reference_trajectory.json").read_text())

    mandatory = {s["tool"] for s in traj_gt.get("mandatory_steps", [])}
    acceptable = set(traj_gt.get("acceptable_exploration", []))
    allowed = mandatory | acceptable | {"submit_root_cause"}

    # Trajectory metrics
    covered = len(mandatory & set(tool_calls))  # distinct mandatory tools hit
    extra = sum(1 for t in tool_calls if t not in allowed)

    # Baseline scenarios have root_cause: null — nothing to score against
    if rc_gt is None or submission is None:
        return EvalScore(
            scenario_id=scenario_id,
            model_id=model_id,
            submitted=submission is not None,
            total_steps=len(tool_calls),
            mandatory_steps_covered=covered,
            mandatory_steps_total=len(mandatory),
            extra_steps=extra,
        )

    app = app_for_scenario(scenario_id)
    gt_component = canonicalize_component(app, rc_gt["component"])
    submitted_component = canonicalize_component(app, submission.component)
    gt_type = canonicalize_root_cause_type(rc_gt["type"])
    submitted_type = canonicalize_root_cause_type(submission.type)
    gt_layer = canonicalize_layer(rc_gt["layer"])
    submitted_layer = canonicalize_layer(submission.layer)

    component_correct = _canonical_match(submitted_component, gt_component)
    type_correct = _canonical_match(submitted_type, gt_type)
    layer_correct = _canonical_match(submitted_layer, gt_layer)
    evidence_recall = _evidence_recall(submission.evidence_ids, gt_evidence_ids)

    return EvalScore(
        scenario_id=scenario_id,
        model_id=model_id,
        submitted=True,
        total_steps=len(tool_calls),
        component_correct=component_correct,
        type_correct=type_correct,
        layer_correct=layer_correct,
        evidence_ids_recall=evidence_recall,
        mandatory_steps_covered=covered,
        mandatory_steps_total=len(mandatory),
        extra_steps=extra,
        submitted_component=submission.component,
        submitted_type=submission.type,
        submitted_layer=submission.layer,
        submitted_explanation=submission.explanation,
        submitted_evidence_ids=submission.evidence_ids or None,
    )
