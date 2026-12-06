"""Local-model feedback for structural failures and pre-solve semantic review."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


FORMULATION_DIAGNOSIS_PROMPT = """Explain the supplied schema or compiler error to
the model that generated the draft. Use the schema, draft, and data catalog to
identify the smallest grounded correction. A numeric parameter and a relation
are not interchangeable. Don't invent names, columns, or requirements. If the
affected part of the draft is missing, explain what to check rather than guessing.
Return only {"instruction":"specific change for the formulation model"}.
Do not return a replacement formulation or executable code."""

FORMULATION_REVIEW_PROMPT = """Compare a structurally valid optimization formulation
with the original problem, not with the draft plan. Check decision variables and
domains, objective direction and terms, units and coefficient bindings, and each
requested constraint for scope, direction, and omissions. Distinguish hard limits
from flexible targets. For a one-sided shortfall penalty, check outcomes below, at,
and above the target: a hard lower bound forbids shortfalls, and a signed gap
rewards overshooting when minimized. A linear shortfall penalty can use a
nonnegative slack variable bounded below by the gap and minimized in the objective.
If prior findings are supplied, verify each fix against the current draft. Accept
equivalent formulations; don't invent requirements or demand a particular notation.
Return only one JSON object:
{"verdict":"accept","findings":[]} when there is no material discrepancy;
{"verdict":"revise","findings":[{"location":"affected parts (including missing ones)",
"evidence":"requested behavior and how the draft differs",
"change":"smallest coordinated correction"}]} for material discrepancies; or
{"verdict":"clarify","question":"specific question"} if the original request
cannot be formulated without an answer. Do not write a replacement formulation."""


class FormulationReviewError(ValueError):
    """Pre-solve review did not clear the formulation."""


class ReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)


class StructuralDiagnosis(ReviewResponse):
    instruction: str


class Discrepancy(ReviewResponse):
    location: str
    evidence: str
    change: str


class FormulationFinding(ReviewResponse):
    verdict: Literal["accept", "revise", "clarify"]
    findings: list[Discrepancy] = Field(default_factory=list)
    question: str | None = None


def diagnose_structure(inputs, error_feedback, request):
    payload = {**inputs, **error_feedback}
    try:
        raw = request(json.dumps(payload, ensure_ascii=False), system_prompt=FORMULATION_DIAGNOSIS_PROMPT)
        return StructuralDiagnosis.model_validate_json(raw or "").instruction
    except (RuntimeError, ValueError):
        # The original, deterministic error is enough to attempt a retry.
        return None


def review_draft(inputs, draft, prior_findings, request):
    payload = {**inputs, "formulation": draft}
    if prior_findings:
        payload["prior_findings"] = prior_findings
    try:
        raw = request(json.dumps(payload, ensure_ascii=False), system_prompt=FORMULATION_REVIEW_PROMPT)
        finding = FormulationFinding.model_validate_json(raw or "")
    except ValueError as error:
        raise FormulationReviewError("The formulation reviewer did not return a valid verdict.") from error
    if (finding.verdict == "revise") != bool(finding.findings) or (
        (finding.verdict == "clarify") != (finding.question is not None)
    ):
        raise FormulationReviewError("The formulation reviewer returned an incomplete or inconsistent verdict.")
    return finding
