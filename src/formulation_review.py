"""Local-model feedback for structural failures and pre-solve semantic review."""

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .compact_expressions import algebra_summary


FORMULATION_DIAGNOSIS_PROMPT = """Explain the supplied schema or compiler error to
the model that generated the draft. Use the schema, draft, and data catalog to
identify the smallest grounded correction. A numeric parameter and a relation
are not interchangeable. Don't invent names, columns, or requirements. If the
affected part of the draft is missing, explain what to check rather than guessing.
Return only a JSON object whose "instruction" field states, in one to three
sentences, which constraint, objective, or declaration to change and the exact
change, using the draft's own names.
Do not return a replacement formulation or executable code."""

OBJECTIVE_WEIGHTS_PROMPT = """Extract only explicit numeric weights in the objective of the user's optimization problem.
An objective weight is a cost, reward, penalty, or other multiplier per decision unit.
Do not include supply, demand, capacities, or bounds. Do not infer missing weights.
For each explicit weight, quote the shortest literal excerpt of the input containing
both its role and its number. Return only {"weights": [{"weight": 5, "evidence": "short exact quote"}]}.
If there are no explicit objective weights, return {"weights": []}."""
_WEIGHT_AUDIT_LOCATION = "objective coefficients (numeric audit)"

REVIEW_CLARIFICATION_PROMPT = """Can the review question be answered from the
original request? Use only the given text. If it answers the question, return
{"answer":"direct answer","evidence":"exact excerpt from the request"}. For
example, nonnegative and continuous means nonnegative real. If the answer
requires an assumption or new information, return {"unanswered":true}."""

FORMULATION_REVIEW_PROMPT = """Compare a structurally valid optimization formulation
with the original problem, not with the draft plan. Start with the algebra view.
Trace each stated objective coefficient to a term or an explicitly bound table
parameter. An unweighted sum does not implement a weighted cost or reward.
When the coefficient audit passed, check the association of each weight to its
variable; matching values alone does not verify their assignment. Each variable's
description states the decision it represents: use it, together with the constraints,
to check associations. Never ask for comments, labels or annotations; a mismatch
between a description and the request is a finding, a terse name is not.
For domains, continuous means real; nonnegative continuous means
nonnegative_real. Do not ask for information that the request already supplies.
If answered_question is supplied, use its exact source excerpt to recheck the
formulation instead of repeating the resolved question.
Check decision variables and domains, direction, units and coefficient bindings, and each
requested constraint for scope, direction, and omissions. Distinguish hard limits
from flexible targets. Check that a documented statistic about the input data
(such as a maximum coefficient) hasn't been turned into a decision constraint.
For a one-sided shortfall penalty, check outcomes below, at,
and above the target: a hard lower bound forbids shortfalls, and a signed gap
rewards overshooting when minimized. A linear shortfall penalty can use a
nonnegative slack variable bounded below by the gap and minimized in the objective.
unused_numbers lists numbers in the request that no term of the formulation uses.
For each, read its excerpt: if it is a coefficient of the objective or of a stated
requirement (for example one item's fat per serving, or one item's water use), the
term or constraint is missing and that is a finding. If it is only a label, or the
formulation already expresses it another way, ignore it.
If prior findings are supplied, verify each fix against the current draft. Accept
equivalent formulations (lhs + s == cap with a nonnegative slack s is the limit
lhs <= cap; lhs == 2 * k with an integer k states that lhs is even); don't invent
requirements or demand a particular notation.
A finding needs a requirement the request states and the draft breaks. If the draft
is right under the request's plain reading, accept it: a category or tier that the
request only reports, and that no stated cost, limit or rule uses, needs no term.
Don't hedge ("clarify if", "if the problem implies"); decide.
Return only one JSON object:
{"verdict":"accept","findings":[]} when there is no material discrepancy;
{"verdict":"revise","findings":[{"location":"affected parts (including missing ones)",
"evidence":"requested behavior and how the draft differs",
"change":"smallest coordinated correction"}]} for material discrepancies; or
{"verdict":"clarify","question":"specific question"} if the original request
cannot be formulated without an answer. Do not write a replacement formulation."""


class FormulationReviewError(ValueError):
    """Pre-solve review did not clear the formulation.

    unreviewed holds the last (problem, model) that compiled, if any, so a caller
    can still inspect or report it; the review gate itself is not relaxed.
    """

    unreviewed = None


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
    # Set only by deterministic checks, which recompute their evidence on every draft.
    checked: bool = Field(default=False, exclude=True)


class ObjectiveWeight(ReviewResponse):
    weight: FiniteFloat
    evidence: str


class ObjectiveWeights(ReviewResponse):
    weights: list[ObjectiveWeight]


class GroundedAnswer(ReviewResponse):
    answer: str
    evidence: str


def _literal_terms(node):
    """Recognize only a direct sum of distinct, positive scalar weights."""
    if node["type"] == "variable" and not node.get("indices"):
        return [(node["name"], 1)]
    if node["type"] == "constant" and node["value"] == 0:
        return []
    if node["type"] != "binary":
        return None
    left, right = node["left"], node["right"]
    if node["operator"] == "+":
        left_terms, right_terms = _literal_terms(left), _literal_terms(right)
        if left_terms is not None and right_terms is not None:
            return left_terms + right_terms
    if node["operator"] == "*":
        if right["type"] == "constant":
            left, right = right, left
        if (left["type"] == "constant" and left["value"] > 0 and right["type"] == "variable"
                and not right.get("indices")):
            return [(right["name"], left["value"])]
    return None


def _check_objective_weights(description, expression, request):
    terms = _literal_terms(expression)
    if not terms or len(terms) < 2 or len(dict(terms)) != len(terms):
        return None
    if not any(character.isdigit() for character in description):
        return None
    try:
        raw = request(description, system_prompt=OBJECTIVE_WEIGHTS_PROMPT)
        weights = ObjectiveWeights.model_validate_json(raw or "").weights
    except (RuntimeError, ValueError):
        return None
    # Only compare a one-to-one list of positive weights with distinct quotes
    # anchored in the actual request. More general algebra needs semantic review.
    quotes = {item.evidence.casefold() for item in weights}
    if len(weights) != len(terms) or len(quotes) != len(weights):
        return None
    for item in weights:
        values = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", item.evidence)
        if (item.weight <= 0 or item.evidence.casefold() not in description.casefold()
                or not any(character.isalpha() for character in item.evidence)
                or item.weight not in {float(value) for value in values}):
            return None
    if sorted(item.weight for item in weights) == sorted(weight for _, weight in terms):
        return dict(terms)
    return FormulationFinding(verdict="revise", findings=[Discrepancy(
        location=_WEIGHT_AUDIT_LOCATION,
        evidence=f"The draft uses {dict(terms)}, but the request assigns weights at: "
                 + "; ".join(item.evidence for item in weights),
        change="Match each weight to its decision variable using the original problem and constraints. "
               "Preserve valid constraints and domains.",
    )])


def diagnose_structure(inputs, error_feedback, request):
    payload = {**inputs, **error_feedback}
    try:
        raw = request(json.dumps(payload, ensure_ascii=False), system_prompt=FORMULATION_DIAGNOSIS_PROMPT)
        instruction = StructuralDiagnosis.model_validate_json(raw or "").instruction.strip()
    except (RuntimeError, ValueError):
        # The original, deterministic error is enough to attempt a retry.
        return None
    # Small models sometimes echo a format description instead of a diagnosis;
    # a sentence that names nothing from the draft adds nothing to the error.
    words = set(re.findall(r"[A-Za-z_]\w*", instruction))
    named = words & _draft_names(inputs, error_feedback)
    return instruction if named and len(instruction) >= 20 else None


def _draft_names(*payloads):
    names = set()
    for payload in payloads:
        text = json.dumps(payload, ensure_ascii=False)
        names.update(re.findall(r'\\?"name\\?":\s*\\?"([A-Za-z_]\w*)', text))
        names.update(re.findall(r"'([A-Za-z_]\w*)'", text))
        # Field names such as objective, sense, or index_sets.
        names.update(re.findall(r'\\?"([A-Za-z_]\w*)\\?":', text))
    return names


_STATED_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(\s*%)?")


def _formulation_numbers(node, found):
    if isinstance(node, dict):
        if node.get("type") == "constant" or ("value" in node and "indices" in node):
            value = node.get("value")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                found.add(round(float(value), 9))
        for value in node.values():
            _formulation_numbers(value, found)
    elif isinstance(node, list):
        for value in node:
            _formulation_numbers(value, found)
    return found


def unused_stated_numbers(description, draft, limit=6):
    """Numbers written in the request that no constant or parameter value uses.

    A dropped coefficient or requirement usually leaves its number unused. Some
    numbers are legitimately absent (implied 0 and 1, labels such as 'machine 1'
    when repeated, or a share encoded as its complement), so this is a review
    hint, not a verdict.
    """
    used = _formulation_numbers([draft.get("objective"), draft.get("constraints"), draft.get("parameters")], set())
    unused = []
    for match in _STATED_NUMBER.finditer(description):
        text = match.group(1)
        value = float(text.replace(",", ""))
        previous = description[:match.start()].split()[-1:] or [""]
        label = re.sub(r"\W", "", previous[0])
        if value in (0, 1) or (label and len(re.findall(
                rf"(?i)\b{re.escape(label)}\s+{re.escape(text)}\b", description)) >= 2):
            continue
        candidates = {round(value, 9), round(value / 100, 9)}
        if candidates & used:
            continue
        excerpt = description[max(0, match.start() - 60):match.end() + 30].strip()
        unused.append({"number": text + (match.group(2) or "").strip(), "excerpt": excerpt})
        if len(unused) == limit:
            break
    return unused


def forced_zero_constraints(model):
    """Constraints that force two or more nonnegative variables to zero.

    sum(a_i x_i) <= 0 with every a_i > 0 and x_i >= 0 (or the mirror image) only
    holds at x = 0. In a word problem that is almost always a share written as
    total <= p * total rather than part <= p * total.
    """
    from pyomo.environ import Constraint, value
    from pyomo.repn import generate_standard_repn

    forced = []
    for constraint in model.component_data_objects(Constraint, active=True):
        repn = generate_standard_repn(constraint.body, compute_values=True)
        if not repn.is_linear() or len(repn.linear_vars) < 2 or repn.constant:
            continue
        if any(var.lb is None or var.lb < 0 for var in repn.linear_vars):
            continue
        upper = None if constraint.upper is None else float(value(constraint.upper))
        lower = None if constraint.lower is None else float(value(constraint.lower))
        coefficients = [float(value) for value in repn.linear_coefs]
        if (upper == 0 and all(value > 0 for value in coefficients)) or (
                lower == 0 and all(value < 0 for value in coefficients)):
            forced.append((constraint.parent_component().name, [var.name for var in repn.linear_vars]))
    return forced


def review_draft(inputs, draft, prior_findings, request, model=None):
    forced = forced_zero_constraints(model) if model is not None else []
    if forced:
        name, variables = forced[0]
        label = getattr(model, "_nl2opt_names", {}).get(name, name)
        return FormulationFinding(verdict="revise", checked=True, findings=[Discrepancy(
            location=f"constraint {label}",
            evidence=f"It holds only when {', '.join(variables)} are all 0, so it forbids every activity it "
                     "mentions. Both sides measure the same total.",
            change="If the request limits a share, compare the one part with the total, e.g. "
                   "part <= 0.4 * (part + other); otherwise restate the requirement as written.",
        )])
    weight_check = _check_objective_weights(inputs["problem"], draft["objective"]["expression"], request)
    if isinstance(weight_check, FormulationFinding):
        return weight_check
    # The compiler already checked AST syntax. Review the actual math and
    # declaration bindings without exposing internal node tags as operators.
    declarations = {key: value for key, value in draft.items() if key not in {"objective", "constraints"}}
    payload = {**inputs, "algebra": algebra_summary(draft), "formulation": declarations}
    # Only when every number must be stated in the draft: table values never appear in it.
    unused = [] if draft.get("data_sources") else unused_stated_numbers(inputs["problem"], draft)
    if unused:
        payload["unused_numbers"] = unused
    if isinstance(weight_check, dict):
        payload["coefficient_audit"] = {
            "verified_expression_coefficients": weight_check,
            "check": "These values match the request; verify each variable's description matches its weight.",
        }
        prior_findings = [item for item in prior_findings if item["location"] != _WEIGHT_AUDIT_LOCATION]
    if prior_findings:
        payload["prior_findings"] = prior_findings
    finding = _review_payload(payload, request)
    if finding.verdict != "clarify":
        return finding

    description = inputs["problem"]
    try:
        raw = request(json.dumps({"problem": description, "question": finding.question}, ensure_ascii=False),
                      system_prompt=REVIEW_CLARIFICATION_PROMPT)
        answer = GroundedAnswer.model_validate_json(raw or "")
    except (ValueError, RuntimeError):
        return finding
    if answer.evidence.casefold() not in description.casefold():
        return finding
    payload["answered_question"] = {"question": finding.question, **answer.model_dump()}
    recheck = _review_payload(payload, request)
    if recheck.verdict == "clarify" and recheck.question == finding.question:
        raise FormulationReviewError(f"The reviewer could not resolve its question: {finding.question}")
    return recheck


def _review_payload(payload, request):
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
