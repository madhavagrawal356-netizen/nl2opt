"""Bounded structural fixes for references in an otherwise schema-valid draft."""

import json
from copy import deepcopy

from pydantic import TypeAdapter

from .schema import Expression, RelationDefinition


INDEX_REPAIR_PROMPT = """Repair the index bindings in one expression subtree of an
LP/MILP. Return only {"replacement": <expression JSON>} or {"replacement": null}
if the intended summation scope is unclear. Every reference's ordered indices
must match its declared sets. Only sums bind new aliases, using the exact shape
{"type":"sum","index_set":"declared set","index":"alias","expression":{...}}.
External aliases are already bound. If a needed alias is unbound, bind it in the
smallest sum justified by the problem; don't sum a scalar or repeat a per-group
term once per item. Preserve arithmetic operators, constants, referenced symbols,
and relation filters. Do not restate the whole formulation or change declarations."""

_EXPRESSION = TypeAdapter(Expression)


def _at_path(value, path):
    for key in path:
        value = value[key]
    return value


def _ground_relation(problem, error, catalog):
    """If the filter names a coefficient table, use exactly its recorded keys."""
    axes = [error.scope.get(index) for index in error.indices]
    bindings = {
        (parameter.data_source, tuple(parameter.data_columns[:-1]))
        for parameter in problem.parameters
        if axes and parameter.index_sets == axes and parameter.data_source is not None
        and error.name in (parameter.name, parameter.data_source)
    }
    source = catalog.get(error.name)
    if source is not None:
        set_columns = {item.name: item.data_column for item in problem.sets}
        columns = tuple(set_columns.get(axis) for axis in axes)
        if (columns and None not in columns and len(set(columns)) == len(columns)
                and set(columns) <= set(source["columns"])):
            bindings.add((error.name, columns))
    if len(bindings) != 1:
        return None
    source, columns = next(iter(bindings))
    for relation in problem.relations:
        if relation.index_sets == axes and relation.data_source == source and tuple(relation.data_columns) == columns:
            return relation
    used = {item.name for item in (*problem.sets, *problem.parameters, *problem.variables,
                                   *problem.constraints, *problem.relations)}
    name = error.name
    while name in used:
        name += "_keys"
    return RelationDefinition(name=name, index_sets=axes, data_source=source, data_columns=list(columns))


def _math_signature(node):
    """Compare arithmetic independently of alias spelling and unfiltered sums."""
    kind = node["type"]
    if kind == "sum":
        body = _math_signature(node["expression"])
        relation = node.get("relation_filter")
        return ("filtered_sum", relation["relation"], body) if relation is not None else body
    if kind == "binary":
        return (kind, node["operator"], _math_signature(node["left"]), _math_signature(node["right"]))
    return (kind, node.get("name"), node.get("value"))


def _repair_indices(problem, error, inputs, request):
    draft = problem.model_dump(mode="json", exclude_none=True)
    root_size = 2 if error.path[0] == "objective" else 4  # one side of a constraint
    path = error.path[:-1] if error.kind == "relation" else error.path
    # Include the outermost local sum that already binds an alias used by the
    # bad reference. Above that sum, unrelated siblings are kept fixed.
    bound = []
    for size in range(root_size, len(path) + 1):
        node = _at_path(draft, path[:size])
        if node["type"] == "sum":
            bound.append((size, node["index"]))
    anchor_size = next((size for size, index in bound if index in error.indices), len(path))
    anchor = path[:anchor_size]
    # Reconstruct outer scope so shadowed names above the subtree stay bound.
    scope = {} if root_size == 2 else dict(zip(problem.constraints[path[1]].indices,
                                               problem.constraints[path[1]].index_sets))
    for size, index in bound:
        if size < anchor_size:
            scope[index] = _at_path(draft, path[:size])["index_set"]

    subtree = _at_path(draft, anchor)
    payload = {
        **inputs,
        "error": str(error), "reference_path": error.path, "replacement_path": anchor,
        "expected_index_sets": error.expected_sets, "external_aliases": scope, "expression": subtree,
        "sets": [item.name for item in problem.sets],
        "symbols": {
            group: {item.name: item.index_sets for item in getattr(problem, group)}
            for group in ("parameters", "variables", "relations")
        },
    }
    try:
        raw = request(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                      system_prompt=INDEX_REPAIR_PROMPT)
        answer = json.loads(raw or "")
        if not isinstance(answer, dict) or set(answer) != {"replacement"} or answer["replacement"] is None:
            return None
        replacement = _EXPRESSION.dump_python(_EXPRESSION.validate_python(answer["replacement"]),
                                              mode="json", exclude_none=True)
    except (ValueError, RuntimeError):
        return None
    if replacement == subtree or _math_signature(replacement) != _math_signature(subtree):
        return None
    return anchor, replacement


def repair_reference(candidate, problem, error, inputs, request):
    """Return a patched draft, retaining the original catalog-facing paths."""
    if error.kind == "relation" and error.expected_sets is None:
        catalog = {entry["name"]: entry for entry in inputs["data_catalog"]}
        relation = _ground_relation(problem, error, catalog)
        if relation is None:
            return None
        candidate = deepcopy(candidate)
        _at_path(candidate, error.path)["relation"] = relation.name
        if relation not in problem.relations:
            candidate.setdefault("relations", []).append(relation.model_dump(mode="json"))
        if relation.data_source not in {source.name for source in problem.data_sources}:
            entry = catalog[relation.data_source]
            candidate.setdefault("data_sources", []).append({key: entry[key] for key in ("name", "path", "format")})
        return candidate
    if error.expected_sets is None:
        return None
    patch = _repair_indices(problem, error, inputs, request)
    if patch is None:
        return None
    path, replacement = patch
    candidate = deepcopy(candidate)
    _at_path(candidate, path[:-1])[path[-1]] = replacement
    return candidate
