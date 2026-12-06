"""Review and, at most once, replace a validated formulation's objective."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .compiler import FormulationStructureError, PyomoCompiler
from .schema import ObjectiveDefinition, OptimizationProblem


OBJECTIVE_REVIEW_PROMPT = """Review the objective against the original problem.
The modeling plan, if present, is a draft, not evidence. The formulation has
passed structural checks; your job is to check its mathematical meaning.
Check direction, coefficient bindings, and aggregation scope. A target per group
must be compared against that group's total, not counted once per item.
Check what happens below, at, and above a target whenever the request defines a
penalty. For a below-target-only penalty, coverage above the target must incur
zero penalty, not a negative reward. A hard lower bound at the target forbids
shortfall; it does not implement a flexible target with a shortfall penalty.
Do not flag algebraically equivalent expressions or invent requirements or data.
Return only {"verdict":"accept"|"revise"|"blocked"|"clarify","reason":"specific explanation"}.
Use revise for objective-only fixes, blocked when a variable or constraint must
also change, and clarify only for ambiguity in the original request. Do not
propose code."""

OBJECTIVE_REPAIR_PROMPT = """Replace only the objective, using the original problem
and review finding. Keep the existing variables, parameters, sets, relations,
and constraints fixed. Never add symbols or data sources. Use <=, >= and = only
as comparisons in constraints, never inside the objective. Use nested sums
to bind every index and explicit type tags in the supplied objective schema.
Return only an ObjectiveDefinition JSON object with sense and expression.
If the problem cannot be modeled by changing only the objective, return only
{"blocked":"what other change is needed"} rather than inventing a workaround."""


class ObjectiveFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)

    verdict: Literal["accept", "revise", "blocked", "clarify"]
    reason: str


class ObjectiveReviewError(ValueError):
    """The opt-in objective review did not clear the formulation for solving."""


class ObjectiveClarificationRequired(ObjectiveReviewError):
    """The objective cannot be decided from the original request."""


def _encode(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _review(problem, inputs, request):
    # Resolved source paths are local implementation details, not model inputs.
    payload = {
        **inputs,
        "formulation": problem.model_dump(mode="json", exclude_none=True, exclude={"data_sources"}),
    }
    raw = request(_encode(payload), system_prompt=OBJECTIVE_REVIEW_PROMPT)
    try:
        finding = ObjectiveFinding.model_validate_json(raw or "")
    except ValueError as error:
        raise ObjectiveReviewError("The objective reviewer did not return a valid verdict.") from error
    if finding.verdict == "clarify":
        raise ObjectiveClarificationRequired(finding.reason)
    return finding, payload


def review_and_repair_objective(problem, model, *, inputs, request, base_dir=None):
    """Review first, then revalidate and re-review any replacement objective."""
    finding, payload = _review(problem, inputs, request)
    if finding.verdict == "accept":
        return problem, model

    # A reviewer can mislabel an objective-only issue as blocked. Let the
    # objective-only repair confirm the blocker or propose a bounded change.
    payload.update(review_finding=finding.reason, objective_schema=ObjectiveDefinition.model_json_schema())
    raw = request(_encode(payload), system_prompt=OBJECTIVE_REPAIR_PROMPT)
    try:
        candidate = json.loads(raw or "")
        if isinstance(candidate, dict) and set(candidate) == {"blocked"}:
            reason = candidate["blocked"]
            if isinstance(reason, str) and reason.strip():
                raise ObjectiveReviewError(f"Objective-only repair is insufficient: {reason}")
        objective = ObjectiveDefinition.model_validate(candidate)
    except ObjectiveReviewError:
        raise
    except ValueError as error:
        raise ObjectiveReviewError("The repair did not return a valid objective.") from error

    repaired = OptimizationProblem.model_validate({**problem.model_dump(), "objective": objective})
    try:
        repaired_model = PyomoCompiler(repaired, base_dir=base_dir).compile()
    except FormulationStructureError as error:
        raise ObjectiveReviewError(f"The replacement objective did not compile: {error}") from error
    except (ValueError, ArithmeticError) as error:
        raise ObjectiveReviewError("The replacement objective could not be compiled against the data.") from error

    recheck, _ = _review(repaired, inputs, request)
    if recheck.verdict != "accept":
        raise ObjectiveReviewError(f"The replacement objective did not pass review: {recheck.reason}")
    return repaired, repaired_model
