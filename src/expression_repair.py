"""Rewrite only the expression an error points at, keeping the rest of a draft.

A full regeneration to fix one constraint often breaks another; a local model
converges faster when it is asked for the one failing expression.
"""

import ast
import json
import re
from copy import deepcopy

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from .compact_expressions import COMPACT_EXPRESSION_SYNTAX, _display_expression, _normalize, _split_scope


EXPRESSION_REPAIR_PROMPT = """Rewrite one expression of an LP/MILP draft so that it fixes
the reported error while keeping what the problem requires. Write compact algebra
as described in compact_expression_syntax. Use only names from declared_symbols
or data_symbols, aliases bound by a sum or by the constraint's own indices, and
numbers stated in the problem. Return only a JSON object with "expression" (for a
constraint, one comparison; for the objective, the linear expression to optimize),
"indices" and "index_sets" (the constraint's scope: one alias per set, or empty
lists for a single row and for the objective), and "new_scalars", a list of
objects with "name" and "value" for numbers the problem states that have no
declared name (otherwise an empty list). The current expression fails, so the same
expression is rejected: change what the error names. Do not change any other part."""

# Total rewrites per generated draft, and per failing expression.
LOCAL_REPAIRS_PER_DRAFT = 4
LOCAL_REPAIRS_PER_EXPRESSION = 2
_CONTEXT_CHARACTERS = 4000

_LOCATION = re.compile(r"(objective|constraints\[(\d+)\])\.expression:")
_NAMED = re.compile(r"(?:Constraint|Cannot compile constraint) '([^']+)'")


class _Scalar(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(pattern=r"^[A-Za-z_]\w*$")
    value: FiniteFloat


class ExpressionRewrite(BaseModel):
    model_config = ConfigDict(extra="ignore")
    expression: str = Field(min_length=1)
    indices: list[str] = Field(default_factory=list)
    index_sets: list[str] = Field(default_factory=list)
    new_scalars: list[_Scalar] = Field(default_factory=list)


def locate_expression(error, submitted, candidate):
    """Return "objective", a constraint position in the submitted draft, or None."""
    constraints = submitted.get("constraints") if isinstance(submitted, dict) else None
    if not isinstance(constraints, list):
        return None
    text = str(error)
    match = _LOCATION.match(text)
    if match:
        if match.group(2) is None:
            return "objective"
        position = int(match.group(2))
        return position if position < len(constraints) else None
    path = getattr(error, "path", None)
    if path and path[0] == "objective" or text.startswith(("Objective:", "Cannot compile objective")):
        return "objective"
    # Expansion appends split bounds after the submitted constraints and keeps
    # their order, so a compiled position below the submitted count is the same item.
    built = candidate.get("constraints") if isinstance(candidate, dict) else None
    built = built if isinstance(built, list) else []
    name = None
    if path and path[0] == "constraints":
        if path[1] < len(constraints):
            return path[1]
        if path[1] < len(built) and isinstance(built[path[1]], dict):
            name = built[path[1]].get("name")
    match = _NAMED.match(text)
    name = name or (match.group(1) if match else None)
    if not isinstance(name, str):
        return None
    for target in (name, name.removesuffix("_upper")):
        positions = [k for k, item in enumerate(constraints) if isinstance(item, dict) and item.get("name") == target]
        if len(positions) == 1:
            return positions[0]
    names = [item.get("name") if isinstance(item, dict) else None for item in built]
    if names.count(name) == 1 and names.index(name) < len(constraints):
        return names.index(name)
    return None


def _shown(expression):
    if isinstance(expression, str):
        return expression
    try:
        return _display_expression(expression)
    except (KeyError, TypeError, AttributeError):
        return json.dumps(expression, ensure_ascii=False)


def _declared(draft):
    sets = [{"name": item.get("name"), **({"elements": item["elements"]} if item.get("elements") else {})}
            for item in draft.get("sets") or [] if isinstance(item, dict)]
    parameters = [{"name": item.get("name"), "index_sets": item.get("index_sets", [])}
                  for item in draft.get("parameters") or [] if isinstance(item, dict)]
    variables = [{key: item.get(key) for key in ("name", "index_sets", "domain", "description") if key in item}
                 for item in draft.get("variables") or [] if isinstance(item, dict)]
    relations = [{"name": item.get("name"), "index_sets": item.get("index_sets", [])}
                 for item in draft.get("relations") or [] if isinstance(item, dict)]
    return {"sets": sets, "parameters": parameters, "variables": variables, "relations": relations}


def _context(draft, location):
    """The other expressions, so a rewrite stays consistent with them."""
    lines = []
    objective = draft.get("objective")
    if location != "objective" and isinstance(objective, dict):
        lines.append(f"objective: {objective.get('sense', '')} {_shown(objective.get('expression'))}")
    for position, item in enumerate(draft.get("constraints") or []):
        if position == location or not isinstance(item, dict):
            continue
        scope = ", ".join(f"{index} in {axis}" for index, axis in zip(item.get("indices") or [],
                                                                     item.get("index_sets") or []))
        lines.append(f"{item.get('name')}{f' for {scope}' if scope else ''}: {_shown(item.get('expression'))}")
    text, kept = 0, []
    for line in lines:
        text += len(line)
        if text > _CONTEXT_CHARACTERS:
            kept.append("...")
            break
        kept.append(line)
    return kept


def _is_comparison(text):
    """Whether a constraint's text compares two sides; unparsable text is left to the compiler."""
    body, _, _ = _split_scope(_normalize(text))
    try:
        node = ast.parse(body.strip(), mode="eval").body
    except SyntaxError:
        return True
    return isinstance(node, ast.Compare)


def rewrite_expression(inputs, submitted, location, error_text, request):
    """Ask for one replacement expression; return a patched copy of the draft, or None."""
    target = submitted.get("objective") if location == "objective" else submitted["constraints"][location]
    if not isinstance(target, dict):
        return None
    current = _shown(target.get("expression"))
    shown_target = {"location": "objective" if location == "objective" else f"constraints[{location}]",
                    **{key: target[key] for key in ("name", "sense", "indices", "index_sets") if key in target},
                    "expression": current}
    payload = {**inputs, "compact_expression_syntax": COMPACT_EXPRESSION_SYNTAX,
               "declared_symbols": _declared(submitted), "other_expressions": _context(submitted, location),
               "expression_to_rewrite": shown_target, "error": error_text}
    try:
        raw = request(json.dumps(payload, ensure_ascii=False), system_prompt=EXPRESSION_REPAIR_PROMPT)
        reply = ExpressionRewrite.model_validate_json(raw or "")
    except (RuntimeError, ValueError, ValidationError):
        return None
    scope = ([], []) if location == "objective" else (reply.indices, reply.index_sets)
    if len(scope[0]) != len(scope[1]):
        return None
    if location != "objective" and not _is_comparison(reply.expression):
        return None
    unchanged_scope = location == "objective" or scope == (target.get("indices") or [], target.get("index_sets") or [])
    if reply.expression.strip() == current.strip() and unchanged_scope and not reply.new_scalars:
        return None
    patched = deepcopy(submitted)
    item = patched["objective"] if location == "objective" else patched["constraints"][location]
    item["expression"] = reply.expression.strip()
    if location != "objective":
        item["indices"], item["index_sets"] = list(scope[0]), list(scope[1])
    declared = {entry.get("name") for group in ("sets", "parameters", "variables", "relations")
                for entry in patched.get(group) or [] if isinstance(entry, dict)}
    for scalar in reply.new_scalars:
        if scalar.name not in declared:
            patched.setdefault("parameters", []).append(
                {"name": scalar.name, "index_sets": [], "values": [{"indices": [], "value": scalar.value}]})
            declared.add(scalar.name)
    return patched
