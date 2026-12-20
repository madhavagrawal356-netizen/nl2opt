"""Lower a small, non-executable algebra notation to the existing expression schema."""

import ast
import re
from copy import deepcopy
from difflib import get_close_matches


COMPACT_EXPRESSION_SYNTAX = """Use strings inside objective.expression and
constraints[*].expression where practical; declarations still use the schema.
Use declared parameter and variable names, e.g. price[i,j] * x[i,j]. A member of
a set with inline elements may be indexed directly, e.g. x['boat']. Over an
ordered set such as periods, x[t-1] is the previous member; before the first
member it is 0, so state any initial value as its own constraint.
Use sum(body for i in Set), including nested or multiple loops:
sum(price[i,j] * x[i,j] for i in Items for j in Locations).
A group constraint declares its scope in indices and index_sets, e.g. indices
["i"], index_sets ["Items"], expression sum(x[i,j] for j in Locations) == 1.
Use <=, >=, or ==.
For a sparse relation only: sum(x[i,j] for j in Locations if (i,j) in Allowed),
or over all its listed pairs: sum(cost[i,j] * x[i,j] for (i,j) in Allowed).
A filter may compare indices or data, which is decided before solving:
sum(x[i,j] for j in Items if j != i), sum(f[e] for e in Edges if target[e] == n);
a constraint may skip rows the same way: x[t] >= 2 if t > 1.
Only numeric literals, parameter and variable references, +, -, *, /, sums and
one comparison are supported. Do not use Python statements or other functions.
For shortage: coverage + slack[g] >= target[g], with nonnegative slack and a
minimized sum of slack. Keep one constraint for the intended bound, not both a
hard target and a soft target. Explicit expression trees are also accepted."""

_ARITHMETIC = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_COMPARISON = {ast.LtE: "<=", ast.GtE: ">=", ast.Eq: "="}


class CompactExpressionError(ValueError):
    """A generated expression could not be lowered to the published schema."""


def compact_draft_schema(schema):
    """Describe the compact wire format without sending unused AST definitions."""
    compact = deepcopy(schema)
    definitions = compact["$defs"]
    for name in ("ObjectiveDefinition", "Constraint"):
        definitions[name]["properties"]["expression"] = {"type": "string"}
    for name in ("BinaryExpression", "ComparisonExpression", "Constant", "ParameterRef", "VariableRef",
                 "RelationFilter", "SumExpression"):
        definitions.pop(name, None)
    return compact


def _index(entry):
    """A bound alias (i) or a literal member of an inline set ('boat' or boat)."""
    if isinstance(entry, ast.Name):
        return entry.id
    if isinstance(entry, ast.Constant) and isinstance(entry.value, (str, int)) and not isinstance(entry.value, bool):
        return str(entry.value)
    if (isinstance(entry, ast.BinOp) and isinstance(entry.op, (ast.Add, ast.Sub)) and isinstance(entry.left, ast.Name)
            and isinstance(entry.right, ast.Constant) and type(entry.right.value) is int and entry.right.value > 0):
        # A lag or lead over an ordered set: x[t-1] is the previous member's value.
        return f"{entry.left.id}{'+' if isinstance(entry.op, ast.Add) else '-'}{entry.right.value}"
    if isinstance(entry, ast.Subscript) and isinstance(entry.value, ast.Name):
        # A lookup: y[package[o]] is y at the member that parameter package names for o.
        inner = _indices(entry.slice)
        if not any("[" in index for index in inner):
            return f"{entry.value.id}[{','.join(inner)}]"
    if isinstance(entry, ast.Attribute) and isinstance(entry.value, ast.Name):
        # A row's column, y[p.a], is the lookup y[a[p]]: the member parameter a names for p.
        return f"{entry.attr}[{entry.value.id}]"
    raise ValueError("indices must be bound aliases, members of an inline set, a lag of an alias, or a "
                     "parameter lookup, such as x[i,j], x['boat'], x[t-1] or x[owner[o]]")


def _indices(node):
    entries = node.elts if isinstance(node, ast.Tuple) else [node]
    if not entries:
        raise ValueError("indices must be bound aliases, such as x[i,j]")
    return [_index(entry) for entry in entries]


_LOOKUP = re.compile(r"([A-Za-z_]\w*)\[([^\[\]]+)\]")


def _index_names(index):
    """Aliases an index uses: o in 'package[o]', t in 't-1'."""
    lookup = _LOOKUP.fullmatch(index)
    if lookup:
        return {part.strip() for part in lookup.group(2).split(",")}
    return {re.sub(r"[+-]\d+$", "", index)}


def _replace_alias(index, alias, member):
    if index == alias:
        return member
    lookup = _LOOKUP.fullmatch(index)
    if lookup:
        inner = [member if part.strip() == alias else part.strip() for part in lookup.group(2).split(",")]
        return f"{lookup.group(1)}[{','.join(inner)}]"
    return index


def _substitute(node, alias, member):
    """Replace free uses of alias by a literal member; an inner sum may rebind it."""
    node = dict(node)
    if node.get("type") in ("variable", "parameter"):
        node["indices"] = [_replace_alias(index, alias, member) for index in node.get("indices", [])]
    elif node.get("type") in ("binary", "comparison"):
        node["left"], node["right"] = _substitute(node["left"], alias, member), _substitute(node["right"], alias, member)
    elif node.get("type") == "sum" and node["index"] != alias:
        node["expression"] = _substitute(node["expression"], alias, member)
        if node.get("relation_filter"):
            relation = dict(node["relation_filter"])
            relation["indices"] = [member if index == alias else index for index in relation["indices"]]
            node["relation_filter"] = relation
        if node.get("conditions"):
            node["conditions"] = [_substitute(condition, alias, member) for condition in node["conditions"]]
    elif node.get("type") == "index" and node.get("name") == alias:
        node["name"] = member
    elif "operator" in node and "type" not in node:
        # An index condition: i != j, t > 1.
        node["left"], node["right"] = _substitute(node["left"], alias, member), _substitute(node["right"], alias, member)
    return node


def _selected_member(condition, alias):
    """'if i == "boat"' selects one member: the sum over i is just its term."""
    if not (isinstance(condition, ast.Compare) and len(condition.ops) == 1 and isinstance(condition.ops[0], ast.Eq)):
        return None
    left, right = condition.left, condition.comparators[0]
    if isinstance(right, ast.Name) and right.id == alias:
        left, right = right, left
    if isinstance(left, ast.Name) and left.id == alias and not (isinstance(right, ast.Name) and right.id == alias):
        return _index(right)
    return None


def _relation_axes(symbols, name):
    kind = symbols.get(name)
    return kind[1] if isinstance(kind, tuple) else None


def _place(axes, given, aliases, bound):
    """Order relation indices: given indices by their known set, new aliases by name, then in order."""
    slots = [None] * len(axes)

    def take(index, axis=None):
        free = [k for k, slot in enumerate(slots) if slot is None]
        matching = [k for k in free if axis is not None and axes[k] == axis]
        slots[(matching or free)[0]] = index

    for index in given:
        take(index, bound.get(index, index if index in axes else None))
    named = [alias for alias in aliases if alias in axes]
    for alias in named:
        take(alias, alias)
    for alias in aliases:
        if alias not in named:
            take(alias)
    return slots


def _filter(condition, symbols, bound, loop_aliases):
    """One sum filter: ('relation', name, indices) or ('member', alias, member)."""
    if isinstance(condition, ast.Compare) and len(condition.ops) == 1:
        operator, right = condition.ops[0], condition.comparators[0]
        if isinstance(operator, ast.In) and isinstance(right, ast.Name):
            indices = _indices(condition.left)
            axes = _relation_axes(symbols, right.id)
            sets = [bound.get(index) for index in indices]
            if (axes and None not in sets and sets != axes and sorted(sets) == sorted(axes)
                    and len(set(axes)) == len(axes)):
                # (package, option) in options, where options lists (option, package).
                indices = [indices[sets.index(axis)] for axis in axes]
            return ("relation", right.id, indices)
        if (isinstance(operator, ast.In) and isinstance(right, ast.Subscript) and isinstance(right.value, ast.Name)
                and _relation_axes(symbols, right.value.id)):
            # package in packages[client]: (package, client) in packages.
            axes = _relation_axes(symbols, right.value.id)
            given, members = _indices(right.slice), _indices(condition.left)
            if len(given) + len(members) == len(axes):
                return ("relation", right.value.id, _place(axes, given, members, bound))
        if isinstance(operator, ast.Eq):
            for alias in loop_aliases:
                member = _selected_member(condition, alias)
                if member is not None and member not in bound:
                    return ("member", alias, member)
    names = {node.id for node in ast.walk(condition) if isinstance(node, ast.Name)}
    if any(symbols.get(name) == "variable" for name in names):
        raise ValueError("a sum filter cannot depend on a decision variable; it selects terms before solving. "
                         "Multiply by the variable instead, or link the decisions with a constraint")
    lowered = _condition(condition, symbols, bound)
    if lowered is not None:
        return ("condition", lowered)
    raise ValueError("the filter must be membership in a declared relation, such as "
                     "'if (i,j) in Allowed' or 'if j in Allowed[i]', or a comparison of indices or data, such as "
                     "'if i != j', 'if t > 1' or 'if target[e] == n'; 'or' and 'not' are not filters. "
                     + _INDICATOR_HINT)


_CONDITION_OPERATORS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


def _condition(node, symbols, bound):
    """'t > 1', 'i != j' or 'target[e] == n': decided per index combination before solving."""
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CONDITION_OPERATORS):
        return None

    def term(side):
        if isinstance(side, ast.Name) and side.id in bound:
            return {"type": "index", "name": side.id}
        if isinstance(side, ast.Constant) and isinstance(side.value, str):
            return {"type": "index", "name": side.value}
        return _lower(side, {**symbols, " bound": bound})

    return {"operator": _CONDITION_OPERATORS[type(node.ops[0])], "left": term(node.left),
            "right": term(node.comparators[0])}


def _conjuncts(condition):
    """'a and b' and 'lo <= t <= hi' are several conditions that must all hold."""
    if isinstance(condition, ast.BoolOp) and isinstance(condition.op, ast.And):
        return [part for value in condition.values for part in _conjuncts(value)]
    if isinstance(condition, ast.Compare) and len(condition.ops) > 1:
        sides = [condition.left, *condition.comparators]
        return [ast.Compare(left=sides[k], ops=[operator], comparators=[sides[k + 1]])
                for k, operator in enumerate(condition.ops)]
    return [condition]


def _condition_names(condition):
    names = set()
    for term in (condition["left"], condition["right"]):
        for node in _nodes(term):
            if node.get("type") == "index":
                names.add(node["name"])
            names.update(name for index in node.get("indices", []) for name in _index_names(index))
    return names


def _nodes(node):
    yield node
    for child in ("left", "right", "expression"):
        if isinstance(node.get(child), dict):
            yield from _nodes(node[child])


def _inferred_set(alias, body, symbols):
    """The set at the alias's position in the declarations it indexes: x[i, chassis] for chassis."""
    index_sets = symbols.get(" index_sets", {})
    found = set()
    for node in ast.walk(body):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in index_sets:
            entries = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            for position, entry in enumerate(entries):
                if isinstance(entry, ast.Name) and entry.id == alias and position < len(index_sets[node.value.id]):
                    found.add(index_sets[node.value.id][position])
    if len(found) != 1:
        raise ValueError(f"state the set of each loop, e.g. 'for {alias} in DeclaredSet'")
    return found.pop()


def _plan_loop(loop, symbols, bound, body):
    """Return the loop's (alias, set) sums and its filters."""
    target, source = loop.target, loop.iter
    if loop.is_async:
        raise ValueError("a sum loop must be 'for alias in DeclaredSet'")
    given, relation = [], None
    if isinstance(source, ast.Subscript) and isinstance(source.value, ast.Name) and _relation_axes(symbols, source.value.id):
        given, relation = _indices(source.slice), source.value.id
    elif isinstance(source, ast.Name) and _relation_axes(symbols, source.id):
        relation = source.id
    if relation is not None:
        axes = _relation_axes(symbols, relation)
        aliases = ([entry.id for entry in target.elts if isinstance(entry, ast.Name)]
                   if isinstance(target, ast.Tuple) else [target.id] if isinstance(target, ast.Name) else [])
        if not aliases or len(given) + len(aliases) != len(axes) or (
                isinstance(target, ast.Tuple) and len(aliases) != len(target.elts)):
            raise ValueError(f"relation {relation!r} lists combinations of {axes}; loop over all of them, "
                             f"e.g. for ({', '.join(f'a{k}' for k in range(len(axes)))}) in {relation}")
        indices = _place(axes, given, aliases, bound)
        sums = [(alias, axes[indices.index(alias)]) for alias in aliases]
        return sums, [("relation", relation, indices)]
    if not isinstance(target, ast.Name):
        raise ValueError("a sum loop must be 'for alias in DeclaredSet', or 'for (i,j) in DeclaredRelation' "
                         "over a relation's listed combinations")
    if isinstance(source, ast.Name) and source.id == _EACH:
        return [(target.id, _inferred_set(target.id, body, symbols))], []
    if not isinstance(source, ast.Name):
        raise ValueError("a sum loop must be 'for alias in DeclaredSet', or 'for (i,j) in DeclaredRelation' "
                         "over a relation's listed combinations")
    return [(target.id, source.id)], []


def _lower_sum(generator, symbols):
    bound = dict(symbols.get(" bound", {}))
    sums, filters = [], []
    for loop in generator.generators:
        loop_sums, loop_filters = _plan_loop(loop, symbols, bound, generator.elt)
        bound.update(loop_sums)
        sums += loop_sums
        aliases = [alias for alias, _ in loop_sums]
        conditions = [part for condition in loop.ifs for part in _conjuncts(condition)]
        filters += loop_filters + [_filter(condition, symbols, dict(bound), aliases) for condition in conditions]
    # Loop aliases are labels; using one as a number gets a specific hint.
    labels = {alias: "alias" for alias, _ in sums if alias not in symbols}
    expression = _lower(generator.elt, {**symbols, **labels, " bound": bound})

    selected = {alias: member for kind, alias, member in (item for item in filters if item[0] == "member")}
    depth = {alias: position for position, (alias, _) in enumerate(sums)}
    tested = {}
    for kind, *details in filters:
        if kind != "condition":
            continue
        # A condition goes on the sum binding its innermost alias; outer aliases are fixed there.
        start = max((depth[name] for name in _condition_names(details[0]) if name in depth), default=0)
        open_sums = [k for k in range(len(sums)) if sums[k][0] not in selected]
        later = [k for k in open_sums if k >= start]
        if not open_sums:
            raise ValueError("a condition needs a sum over a set; every alias here names a single member")
        tested.setdefault(later[0] if later else open_sums[-1], []).append(details[0])
    placed = {}
    for kind, relation, indices in (item for item in filters if item[0] == "relation"):
        # A filter goes on the sum that binds its last alias, or a deeper one that is free.
        start = max((depth[index] for index in indices if index in depth), default=0)
        slots = [k for k in range(start, len(sums)) if k not in placed and sums[k][0] not in selected]
        if not slots:
            raise ValueError("use at most one relation filter per summed alias")
        placed[slots[0]] = {"relation": relation, "indices": indices}
    for position in reversed(range(len(sums))):
        alias, axis = sums[position]
        if alias in selected:
            expression = _substitute(expression, alias, selected[alias])
            continue
        expression = {"type": "sum", "index": alias, "index_set": axis, "expression": expression}
        if position in placed:
            expression["relation_filter"] = placed[position]
        if position in tested:
            expression["conditions"] = tested[position]
    return expression


# Common unambiguous spellings, rewritten to the documented form before parsing:
# a single '=' means equality, and ', j in B' (after 'for i in A' or a sum body)
# is another loop. A bare alias followed by ' in ' never occurs inside an index
# list such as x[i, j] or a filter such as (i, j) in R.
_SINGLE_EQUALS = re.compile(r"(?<![<>=!])=(?!=)")
_COMMA_LOOP = re.compile(r",\s*([A-Za-z_]\w*)\s+in\s+(?=[A-Za-z_])")
# 'for chassis)' or 'for chassis if ...' leaves the set to the indexed declarations.
_EACH = "__each__"
_BARE_LOOP = re.compile(r"\bfor\s+([A-Za-z_]\w*)\s*(?=\)|\s+if\b)")
# 'for a for b in R' is one loop over pairs.
_SHARED_LOOP = re.compile(r"\bfor\s+([A-Za-z_]\w*)\s+for\s+([A-Za-z_]\w*)\s+in\b")


_SCOPE_CLAUSE = re.compile(r"for\s+([A-Za-z_]\w*)\s+in\s+([A-Za-z_]\w*)")
_CLAUSE_KEYWORD = re.compile(r"(?<![\w.'\"])(for|if)\b")


def _top_level_keywords(text):
    """Positions of 'for' and 'if' outside every bracket and string."""
    depth, quote, found = 0, None, []
    for position, character in enumerate(text):
        if quote:
            quote = None if character == quote else quote
        elif character in "'\"":
            quote = character
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif depth == 0 and _CLAUSE_KEYWORD.match(text, position):
            found.append(position)
    return found


def _normalize(text):
    text = _COMMA_LOOP.sub(r" for \1 in ", _SINGLE_EQUALS.sub("==", text))
    text = _SHARED_LOOP.sub(r"for (\1, \2) in", text)
    return _BARE_LOOP.sub(rf"for \1 in {_EACH}", text)


def _split_scope(text):
    """Split 'lhs <= rhs for i in A' into the comparison and its [(i, A)] scope.

    Only a clause outside every bracket is a scope; a sum's own loops are inside
    its parentheses. A trailing 'if' clause limits the rows: 'x[t] >= 2 for t in T if t > 1'.
    Returns the comparison, the scope, and the condition texts.
    """
    positions = _top_level_keywords(text)
    if not positions:
        return text, [], []
    clauses = [text[start:end].strip() for start, end in zip(positions, [*positions[1:], len(text)])]
    scope, conditions = [], []
    for clause in clauses:
        if clause.startswith("if"):
            conditions.append(clause[2:].strip())
            continue
        match = _SCOPE_CLAUSE.fullmatch(clause)
        if match is None:
            return text, [], []  # e.g. 'for (i,j) in R': left for the parser to report
        scope.append(match.groups())
    return text[:positions[0]].rstrip(), scope, conditions


def _lower(node, symbols):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return {"type": "constant", "value": node.value}
    chained = []
    while isinstance(node, ast.Subscript) and isinstance(node.value, ast.Subscript):
        # y[c][r] means y[c,r].
        chained[:0] = _indices(node.slice)
        node = node.value
    if isinstance(node, ast.Name) or (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
        name = node.id if isinstance(node, ast.Name) else node.value.id
        if name not in symbols or symbols[name] == "alias":
            raise ValueError(_unknown_name(name, symbols))
        if isinstance(symbols[name], tuple):
            raise ValueError(f"{name!r} is a relation, not a value; use it in a loop or filter, e.g. "
                             f"sum(x[i,j] for (i,j) in {name})")
        return {"type": symbols[name], "name": name,
                "indices": [*([] if isinstance(node, ast.Name) else _indices(node.slice)), *chained]}
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        return {"type": "binary", "operator": _ARITHMETIC[type(node.op)],
                "left": _lower(node.left, symbols), "right": _lower(node.right, symbols)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return {"type": "binary", "operator": "-", "left": {"type": "constant", "value": 0},
                "right": _lower(node.operand, symbols)}
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARISON:
        return {"type": "comparison", "operator": _COMPARISON[type(node.ops[0])],
                "left": _lower(node.left, symbols), "right": _lower(node.comparators[0], symbols)}
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sum"
            and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp) and not node.keywords):
        return _lower_sum(node.args[0], symbols)
    raise ValueError(_unsupported(node))


_INDICATOR_HINT = ("To include terms only where a condition on the data holds (adjacent, compatible, "
                   "covers), declare a parameter over both sets with value 1 where it holds and 0 "
                   "elsewhere, and multiply: sum(covers[i,j] * x[j] for j in J)")


def _unknown_name(name, symbols):
    if symbols.get(name) == "alias" or name in symbols.get(" scope", ()):
        return (f"{name!r} is a set member label, not a number. For a numeric value per member, declare a "
                f"parameter over that set (e.g. size[{name}]) with one value per member")
    declared = [key for key, kind in symbols.items() if kind in ("parameter", "variable")]
    close = get_close_matches(name, declared, n=3, cutoff=0.6)
    hint = (f"; did you mean {', '.join(map(repr, close))}?" if close else
            "; declare it, e.g. a scalar parameter with the value the request states")
    return f"unknown variable or parameter {name!r}{hint}"


def _unsupported(node):
    """Name the unsupported construct and the linear form that replaces it."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return ("'%' is not linear. For a parity or remainder condition write expr == m * k + r with a new "
                "integer variable k (indexed like the constraint), e.g. sum(...) == 2 * k[j] + r[j]")
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.BitXor)):
        return "powers ('**' or '^') are not supported; use products of a constant and one variable term"
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Lt, ast.Gt)):
        return ("strict '<' and '>' are not supported; use <= or >=. When both sides are integer and the "
                "request needs a strict gap, write lhs >= rhs + 1")
    if isinstance(node, (ast.BoolOp, ast.Compare)):
        return ("'and', 'or' and chained or nested comparisons are not supported; a constraint has one "
                "comparison, and a sum filter is only 'if (i,j) in DeclaredRelation'. " + _INDICATOR_HINT)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min", "abs"):
        return (f"{node.func.id}(...) is not linear. Introduce a variable z: for a minimized max (or maximized "
                f"min), write one constraint z >= term (or z <= term) per term, e.g. z >= t[q] with "
                f"indices ['q'], and use z in the objective")
    if isinstance(node, ast.Call):
        return "function calls other than sum(...) are not supported"
    return f"unsupported algebra syntax: {type(node).__name__}"


def expand_compact_expressions(candidate, known_symbols=None, known_index_sets=None):
    """Expand only expression strings; validation still checks the resulting AST.

    known_symbols maps names declared outside the draft (such as data-backed
    parameters) to their kind, or a relation to ("relation", index_sets);
    declarations in the draft take precedence.
    """
    if not isinstance(candidate, dict):
        return candidate
    objective, constraints = candidate.get("objective"), candidate.get("constraints")
    locations = [(None, objective)]
    if isinstance(constraints, list):
        locations.extend(enumerate(constraints))
    if not any(isinstance(item, dict) and isinstance(item.get("expression"), str) for _, item in locations):
        return candidate

    expanded = _identifier_names(deepcopy(candidate))
    symbols = dict(known_symbols or {})
    for key, kind in (("parameters", "parameter"), ("variables", "variable")):
        declarations = expanded.get(key)
        if isinstance(declarations, list):
            symbols.update({item["name"]: kind for item in declarations
                            if isinstance(item, dict) and isinstance(item.get("name"), str)})
    index_sets = dict(known_index_sets or {})
    for key in ("parameters", "variables"):
        for item in expanded.get(key) or []:
            if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("index_sets"), list):
                index_sets[item["name"]] = item["index_sets"]
    symbols[" index_sets"] = index_sets
    relations = expanded.get("relations")
    if isinstance(relations, list):
        symbols.update({item["name"]: ("relation", list(item["index_sets"])) for item in relations
                        if isinstance(item, dict) and isinstance(item.get("name"), str)
                        and isinstance(item.get("index_sets"), list)})
    objective, constraints = expanded.get("objective"), expanded.get("constraints")
    locations = [(None, objective)]
    if isinstance(constraints, list):
        locations.extend(enumerate(constraints))
    bounds = []
    for index, item in locations:
        if not isinstance(item, dict) or not isinstance(item.get("expression"), str):
            continue
        location = "objective" if index is None else f"constraints[{index}]"
        text, scope, conditions = _normalize(item["expression"].strip()), [], []
        if index is not None:
            text, scope, conditions = _split_scope(text)
        if scope:
            # A trailing 'for i in A' states the constraint's scope in algebra.
            aliases, sets = [alias for alias, _ in scope], [name for _, name in scope]
            declared = (item.get("indices") or [], item.get("index_sets") or [])
            target = expanded["constraints"][index]
            if declared == ([], []):
                target["indices"], target["index_sets"] = aliases, sets
            elif declared != (aliases, sets):
                raise CompactExpressionError(
                    f"{location}.expression: the trailing 'for' scope {list(zip(aliases, sets))} differs from "
                    f"indices {declared[0]} over index_sets {declared[1]}; state the scope only in those fields")
        try:
            tree = ast.parse(text, mode="eval").body
            if conditions:
                constraint = expanded["constraints"][index]
                rows = dict(zip(constraint.get("indices") or [], constraint.get("index_sets") or []))
                constraint["conditions"] = [_row_condition(part, symbols, rows) for text_part in conditions
                                            for part in _conjuncts(ast.parse(text_part, mode="eval").body)]
            chain = _chained_bounds(tree) if index is not None else None
            if chain:
                # 'lo <= expr <= hi' is two constraints sharing one scope.
                tree, upper = chain
                bounds.append({**expanded["constraints"][index], "name": f"{item.get('name', 'bound')}_upper",
                               "expression": _lower(upper, symbols)})
            if index is not None and not isinstance(tree, (ast.Compare, ast.BoolOp)):
                raise ValueError("a constraint compares two sides with <=, >= or ==, e.g. "
                                 "'sum(a[i] * x[i] for i in I) <= b'; this one has no comparison")
            constraint = expanded["constraints"][index] if index is not None else {}
            aliases = constraint.get("indices") or []
            scoped = {**symbols, " scope": tuple(aliases),
                      " bound": dict(zip(aliases, constraint.get("index_sets") or []))}
            expression = _lower(tree, scoped)
        except SyntaxError as error:
            excerpt = (error.text or "").strip()[:180]
            hint = ""
            if re.search(r"\bmod\b|%", text):
                hint = ". " + _unsupported(ast.BinOp(left=ast.Name("a"), op=ast.Mod(), right=ast.Constant(2)))
            raise CompactExpressionError(
                f"{location}.expression: {error.msg} at column {error.offset}: {excerpt!r}{hint}"
            ) from error
        except (ValueError, RecursionError) as error:
            raise CompactExpressionError(f"{location}.expression: {error}") from error
        target = expanded["objective"] if index is None else expanded["constraints"][index]
        target["expression"] = expression
    if bounds:
        expanded["constraints"].extend(bounds)
    return expanded


def _row_condition(node, symbols, rows):
    """A constraint's 'if' clause: which rows exist, decided before solving."""
    names = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}
    if any(symbols.get(name) == "variable" for name in names):
        raise ValueError("a constraint's 'if' clause selects rows before solving, so it cannot depend on a "
                         "decision variable")
    lowered = _condition(node, symbols, rows)
    if lowered is None:
        raise ValueError("a constraint's 'if' clause compares indices or data, such as 'for t in T if t > 1' "
                         "or 'for i in I if cap[i] > 0'; 'or' and 'not' are not supported")
    return lowered


def _chained_bounds(node):
    """Split 'a <= b <= c' (or with >=) into the comparisons a <= b and b <= c."""
    if not (isinstance(node, ast.Compare) and len(node.ops) == 2):
        return None
    kinds = {type(op) for op in node.ops}
    if kinds not in ({ast.LtE}, {ast.GtE}):
        return None
    middle = node.comparators[0]
    return (ast.Compare(left=node.left, ops=[node.ops[0]], comparators=[middle]),
            ast.Compare(left=middle, ops=[node.ops[1]], comparators=[node.comparators[1]]))


def _identifier_names(draft):
    """Rename declared names such as 'Steel Capacity' to identifiers in declarations and expressions."""
    renames = {}
    for key in ("sets", "parameters", "variables"):
        for item in draft.get(key) or []:
            name = item.get("name") if isinstance(item, dict) else None
            if isinstance(name, str) and not name.isidentifier():
                identifier = re.sub(r"\W+", "_", name.strip()).strip("_")
                if identifier and identifier[0].isdigit():
                    identifier = f"_{identifier}"
                if identifier.isidentifier():
                    renames[name] = identifier
    taken = {item.get("name") for key in ("sets", "parameters", "variables")
             for item in draft.get(key) or [] if isinstance(item, dict)}
    renames = {old: new for old, new in renames.items() if new not in taken}
    if not renames:
        return draft
    for key in ("sets", "parameters", "variables", "constraints"):
        for item in draft.get(key) or []:
            if not isinstance(item, dict):
                continue
            if key != "constraints" and item.get("name") in renames:
                item["name"] = renames[item["name"]]
            if isinstance(item.get("index_sets"), list):
                item["index_sets"] = [renames.get(name, name) for name in item["index_sets"]]
    ordered = sorted(renames, key=len, reverse=True)
    for item in [draft.get("objective"), *(draft.get("constraints") or [])]:
        if isinstance(item, dict) and isinstance(item.get("expression"), str):
            text = item["expression"]
            for old in ordered:
                text = re.sub(rf"(?<![\w]){re.escape(old)}(?![\w])", renames[old], text)
            item["expression"] = text
    return draft


def _display_expression(node):
    kind = node.get("type", "comparison")
    if kind == "constant":
        return str(node["value"])
    if kind == "index":
        return node["name"]
    if kind in ("variable", "parameter"):
        indices = node.get("indices", [])
        return node["name"] + (f"[{','.join(indices)}]" if indices else "")
    if kind in ("binary", "comparison"):
        left, right = _display_expression(node["left"]), _display_expression(node["right"])
        return f"({left} {node['operator']} {right})"
    relation = node.get("relation_filter")
    condition = f" if ({','.join(relation['indices'])}) in {relation['relation']}" if relation else ""
    condition += "".join(f" if {_display_expression(item)}" for item in node.get("conditions") or [])
    return f"sum({_display_expression(node['expression'])} for {node['index']} in {node['index_set']}{condition})"


def algebra_summary(draft):
    """Render the already validated expressions without reinterpreting them."""
    objective = draft["objective"]
    constraints = []
    for item in draft["constraints"]:
        scopes = ", ".join(f"{index} in {axis}" for index, axis in zip(item.get("indices", []),
                                                                      item.get("index_sets", [])))
        scopes += "".join(f" if {_display_expression(condition)}" for condition in item.get("conditions") or [])
        constraints.append({"name": item["name"], "scope": scopes,
                            "expression": _display_expression(item["expression"])})
    return {"objective": f"{objective['sense']} {_display_expression(objective['expression'])}",
            "variables": {item["name"]: item["domain"] for item in draft["variables"]},
            "constraints": constraints}
