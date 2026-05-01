from harness.schemas import EvalScore, RootCauseSubmission


def test_root_cause_submission_valid():
    s = RootCauseSubmission(
        component="paymentservice",
        layer="backend",
        type="service_error",
        explanation="payment spans show errors",
    )
    assert s.component == "paymentservice"


def test_eval_score_rc_correct_requires_both():
    s = EvalScore(
        scenario_id="SCEN-005",
        model_id="claude-3-5-sonnet",
        submitted=True,
        total_steps=3,
        component_correct=True,
        type_correct=False,
        layer_correct=True,
        mandatory_steps_covered=2,
        mandatory_steps_total=3,
        extra_steps=0,
        submitted_component="paymentservice",
        submitted_type="latency",
        submitted_layer="backend",
        submitted_explanation="...",
    )
    assert s.rc_correct is False  # type mismatch


def test_eval_score_rc_correct_when_both_match():
    s = EvalScore(
        scenario_id="SCEN-005",
        model_id="claude-3-5-sonnet",
        submitted=True,
        total_steps=3,
        component_correct=True,
        type_correct=True,
        layer_correct=True,
        mandatory_steps_covered=2,
        mandatory_steps_total=3,
        extra_steps=0,
        submitted_component="paymentservice",
        submitted_type="service_error",
        submitted_layer="backend",
        submitted_explanation="...",
    )
    assert s.rc_correct is True
