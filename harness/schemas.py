from __future__ import annotations

from pydantic import BaseModel, model_validator


class RootCauseSubmission(BaseModel):
    component: str
    layer: str
    type: str
    explanation: str
    evidence_ids: list[str] = []


class EvalScore(BaseModel):
    scenario_id: str
    model_id: str

    # Did the agent call submit_root_cause?
    submitted: bool
    total_steps: int

    # Root cause accuracy (None when submitted=False)
    component_correct: bool | None = None
    type_correct: bool | None = None
    layer_correct: bool | None = None
    rc_correct: bool | None = None  # component AND type both correct

    # Evidence recall: fraction of ground truth evidence_ids cited by the agent
    # None when submitted=False or ground truth has no evidence_ids
    evidence_ids_recall: float | None = None

    # Trajectory
    mandatory_steps_covered: int = 0
    mandatory_steps_total: int = 0
    extra_steps: int = 0

    # The agent's actual submission
    submitted_component: str | None = None
    submitted_type: str | None = None
    submitted_layer: str | None = None
    submitted_explanation: str | None = None
    submitted_evidence_ids: list[str] | None = None

    @model_validator(mode="after")
    def compute_rc_correct(self) -> "EvalScore":
        if self.component_correct is not None and self.type_correct is not None:
            self.rc_correct = self.component_correct and self.type_correct
        return self

    @property
    def mandatory_coverage_rate(self) -> float:
        if self.mandatory_steps_total == 0:
            return 1.0
        return self.mandatory_steps_covered / self.mandatory_steps_total

    @property
    def partial_credit_equal(self) -> float | None:
        """Equal-weighted partial credit: (component + layer + type) / 3."""
        if self.component_correct is None:
            return None
        return (
            int(self.component_correct)
            + int(self.layer_correct or False)
            + int(self.type_correct or False)
        ) / 3.0

    @property
    def partial_credit_component_heavy(self) -> float | None:
        """Component-heavy partial credit: 0.5*component + 0.2*layer + 0.3*type."""
        if self.component_correct is None:
            return None
        return (
            0.5 * int(self.component_correct)
            + 0.2 * int(self.layer_correct or False)
            + 0.3 * int(self.type_correct or False)
        )
