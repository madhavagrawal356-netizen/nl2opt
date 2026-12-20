import re
from collections import defaultdict
from math import isfinite
from numbers import Real
from operator import add, eq, ge, gt, le, lt, mul, ne, sub, truediv
from pathlib import Path

import pandas as pd
from pyomo import environ as pyo

if __package__:
    from .schema import OptimizationProblem, ParameterRef
else:
    from schema import OptimizationProblem, ParameterRef


DOMAINS = {
    "real": pyo.Reals,
    "nonnegative_real": pyo.NonNegativeReals,
    "integer": pyo.Integers,
    "nonnegative_integer": pyo.NonNegativeIntegers,
    "binary": pyo.Binary,
}
ARITHMETIC = {"+": add, "-": sub, "*": mul, "/": truediv}
COMPARISONS = {"<=": le, ">=": ge, "=": eq}
CONDITIONS = {"==": eq, "!=": ne, "<": lt, "<=": le, ">": gt, ">=": ge}
# 't-1' or 't+2': the member that many places before or after t in the set's order.
# As in GAMS, a lag or lead beyond either end of the set refers to nothing and is 0.
LAGGED_INDEX = re.compile(r"([A-Za-z_]\w*)([+-]\d+)")
# 'package[o]': the member a parameter names, read from the data before solving.
LOOKUP_INDEX = re.compile(r"([A-Za-z_]\w*)\[([^\[\]]+)\]")
# A number is never an alias, so it names a member even of a set loaded from data.
NUMERIC_LABEL = re.compile(r"-?\d+(?:\.\d+)?")
# Constraint rows plus sum members enumerated while building one model. A filter over
# a full cross product can need billions of steps and stall the run; stop with a
# hint instead. Ten million steps (about a minute) is far above a large benchmark model.
WORK_LIMIT = 10_000_000


def _lookup(index):
    """('package', ['o']) for the lookup index 'package[o]', or None."""
    match = LOOKUP_INDEX.fullmatch(index)
    return (match.group(1), [part.strip() for part in match.group(2).split(",")]) if match else None


def _index_aliases(index):
    """The aliases an index depends on: o for 'package[o]', t for 't-1', the index itself otherwise."""
    lookup = _lookup(index)
    return set(lookup[1]) if lookup else {_alias_of(index)}


def _alias_of(index):
    """The alias a reference index depends on: t for 't-1', the index itself otherwise."""
    lagged = LAGGED_INDEX.fullmatch(index)
    return lagged.group(1) if lagged else index


def _free_aliases(expression):
    """Index names an expression uses that no sum inside it binds."""
    kind = expression.type
    if kind in {"parameter", "variable"}:
        return {alias for index in expression.indices for alias in _index_aliases(index)}
    if kind == "sum":
        used = _free_aliases(expression.expression)
        if expression.relation_filter is not None:
            used |= set(expression.relation_filter.indices)
        used |= _condition_aliases(expression.conditions)
        return used - {expression.index}
    if kind in {"binary", "comparison"}:
        return _free_aliases(expression.left) | _free_aliases(expression.right)
    return set()


def _condition_aliases(conditions):
    """Index names conditions use; a number is a label, never an alias."""
    used = set()
    for condition in conditions:
        for term in (condition.left, condition.right):
            used |= ({term.name} if term.type == "index" else _free_aliases(term))
    return {name for name in used if not NUMERIC_LABEL.fullmatch(name)}


def _comparable(value):
    """A label that reads as a number compares as that number."""
    if isinstance(value, str) and NUMERIC_LABEL.fullmatch(value.strip()):
        return float(value)
    return value


def _additive_terms(expression):
    """Split a + b - c into its terms; a product or quotient is one term."""
    if expression.type == "binary" and expression.operator in {"+", "-"}:
        return _additive_terms(expression.left) + _additive_terms(expression.right)
    return [expression]


def _has_variable(expression):
    kind = expression.type
    if kind == "variable":
        return True
    if kind == "sum":
        return _has_variable(expression.expression)
    if kind in {"binary", "comparison"}:
        return _has_variable(expression.left) or _has_variable(expression.right)
    return False


class FormulationStructureError(ValueError):
    """A formulation error detected before any data rows are read."""


class ExpressionReferenceError(FormulationStructureError):
    """A bad reference, with a path into the submitted expression tree."""

    def __init__(self, message, *, path, scope, kind, name, indices, expected_sets=None):
        super().__init__(message)
        self.path = path
        self.scope = scope
        self.kind = kind
        self.name = name
        self.indices = indices
        self.expected_sets = expected_sets


class PyomoCompiler:
    """Compile a structured linear or mixed-integer formulation into Pyomo."""

    def __init__(self, problem: OptimizationProblem, *, base_dir: Path | None = None):
        self.problem = problem
        self.base_dir = Path.cwd() if base_dir is None else Path(base_dir)
        self.model = pyo.ConcreteModel()
        self._sources = {source.name: source for source in problem.data_sources}
        self._tables = {}
        self._relation_groups = {}
        self._component_names = {}
        self._work = 0

    def compile(self):
        self.model = pyo.ConcreteModel()
        self.model._nl2opt_names = {}
        self._tables.clear()
        self._relation_groups.clear()
        self._component_names.clear()
        self._work = 0
        try:
            self._validate()
        except FormulationStructureError:
            raise
        except ValueError as error:
            raise FormulationStructureError(str(error)) from error
        self._declared_sets = {item.name: item.index_sets
                               for item in (*self.problem.parameters, *self.problem.variables)}
        self.compile_sets()
        self.compile_parameters()
        self.compile_relations()
        self.compile_variables()
        self.compile_objective()
        self.compile_constraints()
        return self.model

    def _validate(self):
        problem = self.problem
        set_names = {item.name for item in problem.sets}
        parameters = {item.name: item.index_sets for item in problem.parameters}
        variables = {item.name: item.index_sets for item in problem.variables}
        relations = {item.name: item.index_sets for item in problem.relations}
        for item in (*problem.sets, *problem.parameters, *problem.variables,
                     *problem.relations, *problem.constraints):
            name = item.name
            if not name.strip() or name in self._component_names:
                raise ValueError(f"Duplicate or blank component name: {name!r}.")
            internal_name = name
            if name == "objective" or name.startswith("_") or hasattr(self.model, name):
                internal_name = f"_nl2opt_component_{len(self._component_names)}"
                self.model._nl2opt_names[internal_name] = name
            self._component_names[name] = internal_name
        if len(self._sources) != len(problem.data_sources):
            raise ValueError("Data source names must be unique.")

        for item in (*problem.parameters, *problem.variables, *problem.relations, *problem.constraints):
            unknown = set(item.index_sets) - set_names
            if unknown:
                raise ValueError(f"{item.name!r} uses unknown sets: {sorted(unknown)}.")

        for item in (*problem.sets, *problem.parameters, *problem.relations):
            if item.data_source is not None and item.data_source not in self._sources:
                raise ValueError(f"{item.name!r} uses unknown data source {item.data_source!r}.")
        for item in problem.sets:
            if item.data_source is not None and (not item.data_column or item.elements):
                raise ValueError(f"Set {item.name!r} requires a column and no inline elements when using a data source.")
            if item.data_source is None and item.data_column is not None:
                raise ValueError(f"Set {item.name!r} specifies a column without a data source.")
        for item in problem.parameters:
            if item.data_source is not None:
                if item.values or len(item.data_columns) != len(item.index_sets) + 1:
                    raise ValueError(f"Parameter {item.name!r} requires index columns followed by one value column, without inline values.")
            elif item.data_columns:
                raise ValueError(f"Parameter {item.name!r} specifies columns without a data source.")
        for item in problem.relations:
            if not item.index_sets or len(item.data_columns) != len(item.index_sets):
                raise ValueError(f"Relation {item.name!r} requires one column per index set.")
        if problem.problem_type == "LP" and any(
            item.domain not in {"real", "nonnegative_real"} for item in problem.variables
        ):
            # The label is descriptive; the variable domains define the problem class.
            problem.problem_type = "MILP"
        members = {item.name: set(item.elements) for item in problem.sets if item.data_source is None}
        self._normalize_constraint_scopes(members)
        # Labels of data-backed sets allow literal members such as cost['Resource', t]. A bound
        # alias still wins, and constraint scopes are normalized with inline members only, since
        # short data labels could collide with alias names.
        labels = dict(members)
        for item in problem.sets:
            if item.data_source is not None and item.data_source in self._sources:
                try:
                    labels[item.name] = {self._label(value)
                                         for (value,) in self._rows(item.data_source, [item.data_column])}
                except ValueError:
                    pass  # Reported with context when the sets are compiled.
        self._fill_single_member_references(labels)

        def check_nonempty(set_name):
            if set_name in members and not members[set_name]:
                raise ValueError(f"Set {set_name!r} has no elements and no data source, so everything over it "
                                 "vanishes. List its members, or use scalar variables.")

        for item in (*problem.parameters, *problem.variables, *problem.constraints):
            for set_name in item.index_sets:
                check_nonempty(set_name)

        def check_reference(kind, name, indices, indices_by_name, scope, path):
            label = "Objective" if path[0] == "objective" else f"Constraint {problem.constraints[path[1]].name!r}"
            if name not in indices_by_name:
                raise ExpressionReferenceError(
                    f"{label}: Unknown {kind} {name!r}.", path=path, scope=scope,
                    kind=kind, name=name, indices=indices,
                )
            expected_sets = indices_by_name[name]
            looked_up = set()
            for position, index in enumerate(indices):
                lookup = _lookup(index)
                if lookup is None or position >= len(expected_sets) or index in scope:
                    continue
                if lookup[0] in variables:
                    raise ValueError(f"{name}[{index}]: an index cannot depend on the decision variable "
                                     f"{lookup[0]!r}; it must be a parameter whose values name members")
                # Its values must name members of the expected set; that is checked against the data.
                check_reference("parameter", lookup[0], lookup[1], parameters, scope, path)
                looked_up.add(position)
            # A bound alias wins; otherwise an index may name a member of the inline set it indexes.
            actual_sets = [
                expected_sets[position] if position in looked_up
                else scope[index] if index in scope
                else scope[_alias_of(index)] if _alias_of(index) in scope
                else expected_sets[position] if (position < len(expected_sets) and (
                    index in labels.get(expected_sets[position], ())
                    or (expected_sets[position] not in labels and NUMERIC_LABEL.fullmatch(index))))
                else None
                for position, index in enumerate(indices)
            ]
            if actual_sets != expected_sets:
                unbound = [index for index, axis in zip(indices, actual_sets) if axis is None]
                hint = (f" {unbound} are neither bound aliases nor members of the set at that position."
                        if unbound else "")
                if len(indices) < len(expected_sets):
                    missing = expected_sets[len(indices):]
                    examples = [min(labels[axis], key=str, default=None) if axis in labels else None
                                for axis in missing]
                    shown = ", ".join([*map(str, indices)] + [
                        str(example) if example is not None else f"<{axis} alias>"
                        for example, axis in zip(examples, missing)])
                    hint += (f" Give one index per set: bind an alias over {missing} in the constraint or "
                             f"sum, or name a single member, e.g. {name}[{shown}].")
                raise ExpressionReferenceError(
                    f"{label}: {kind.capitalize()} {name!r} needs indices over {expected_sets}; "
                    f"got {indices} bound to {actual_sets}.{hint}", path=path, scope=scope,
                    kind=kind, name=name, indices=indices, expected_sets=expected_sets,
                )

        known_labels = set().union(*labels.values()) if labels else set()

        def check_conditions(conditions, scope, path):
            for position, condition in enumerate(conditions):
                for side in ("left", "right"):
                    term = getattr(condition, side)
                    if term.type == "index":
                        if (term.name not in scope and term.name not in known_labels
                                and not NUMERIC_LABEL.fullmatch(term.name)):
                            raise ValueError(f"the condition uses {term.name!r}, which is neither a bound alias "
                                             "nor a member of a set")
                    elif depends_on_variables(term, scope, (*path, position, side)):
                        raise ValueError("a condition selects terms before solving, so it cannot depend on a "
                                         "decision variable; multiply by the variable or add a constraint instead")

        def depends_on_variables(expression, scope, path):
            kind = expression.type
            if kind == "constant":
                return False
            if kind == "parameter":
                check_reference(kind, expression.name, expression.indices, parameters, scope, path)
                return False
            if kind == "variable":
                check_reference(kind, expression.name, expression.indices, variables, scope, path)
                return True
            if kind == "binary":
                left = depends_on_variables(expression.left, scope, (*path, "left"))
                right = depends_on_variables(expression.right, scope, (*path, "right"))
                if expression.operator == "*" and left and right:
                    raise ValueError("Nonlinear multiplication: both operands depend on decision variables.")
                if expression.operator == "/" and right:
                    raise ValueError("Nonlinear division: the denominator depends on decision variables.")
                return left or right
            if kind == "sum":
                if expression.index_set not in set_names:
                    raise ValueError(f"Summation uses unknown set {expression.index_set!r}.")
                check_nonempty(expression.index_set)
                for term in _additive_terms(expression.expression):
                    if expression.index not in _free_aliases(term) and _has_variable(term):
                        raise ValueError(
                            f"In sum over {expression.index!r} in {expression.index_set!r}, a variable term does "
                            f"not use {expression.index!r}, so it is added once per member. Move it outside the "
                            "sum, or index it by the sum's alias.")
                nested = {**scope, expression.index: expression.index_set}
                relation = expression.relation_filter
                if relation is not None:
                    check_reference("relation", relation.relation, relation.indices, relations, nested,
                                    (*path, "relation_filter"))
                check_conditions(expression.conditions, nested, (*path, "conditions"))
                return depends_on_variables(expression.expression, nested, (*path, "expression"))
            raise ValueError("Comparisons belong at the root of a constraint, not inside arithmetic.")

        try:
            depends_on_variables(problem.objective.expression, {}, ("objective", "expression"))
        except ExpressionReferenceError:
            raise
        except ValueError as error:
            raise ValueError(f"Objective: {error}") from error
        for position, item in enumerate(problem.constraints):
            if len(item.indices) != len(item.index_sets) or len(set(item.indices)) != len(item.indices):
                raise ValueError(f"Constraint {item.name!r} requires one distinct index per index set.")
            if item.expression.operator not in COMPARISONS:
                raise ValueError(f"Constraint {item.name!r}: use <=, >=, or =; strict inequalities are not supported.")
            scope = dict(zip(item.indices, item.index_sets))
            path = ("constraints", position, "expression")
            try:
                check_conditions(item.conditions, scope, ("constraints", position, "conditions"))
                depends_on_variables(item.expression.left, scope, (*path, "left"))
                depends_on_variables(item.expression.right, scope, (*path, "right"))
            except ExpressionReferenceError:
                raise
            except ValueError as error:
                raise ValueError(f"Constraint {item.name!r}: {error}") from error

    def _normalize_constraint_scopes(self, members):
        """Drop constraint indices that cannot vary the row; the model is unchanged.

        An index named after a member of its own inline set is that member, not an
        alias. An alias the expression never uses freely (unreferenced, or rebound
        by an inner sum) only repeats one identical row per member.
        """
        all_members = set().union(*members.values()) if members else set()
        normalized = []
        for item in self.problem.constraints:
            if len(item.indices) == len(item.index_sets):
                scope = [(index, axis) for index, axis in zip(item.indices, item.index_sets)
                         if index not in members.get(axis, ()) and not NUMERIC_LABEL.fullmatch(index)]
                free = _free_aliases(item.expression) | _condition_aliases(item.conditions)
                # One declared alias the expression never uses and one name it uses but never
                # binds (indices ["period"] with x[p]): the unbound name is the intended alias.
                unused = [position for position, (index, _) in enumerate(scope) if index not in free]
                unbound = sorted(free - {index for index, _ in scope} - all_members)
                if len(unused) == 1 and len(unbound) == 1:
                    position = unused[0]
                    scope[position] = (unbound[0], scope[position][1])
                scope = [(index, axis) for index, axis in scope if index in free]
                if [index for index, _ in scope] != item.indices:
                    item = item.model_copy(update={"indices": [index for index, _ in scope],
                                                   "index_sets": [axis for _, axis in scope]})
            normalized.append(item)
        self.problem.constraints = normalized

    def _fill_single_member_references(self, members):
        """Index a bare reference by the one member its constraint names on that set.

        In 'fleet[1] = balance' with balance indexed over periods, the only reading
        that indexes balance consistently is balance[1]. Nothing is filled when the
        constraint names no member, or several, of a set the reference needs.
        """
        expected = {item.name: item.index_sets for item in (*self.problem.parameters, *self.problem.variables)}
        for item in self.problem.constraints:
            references, literals = [], defaultdict(set)
            pending = [(item.expression, set(item.indices))]
            while pending:
                node, bound = pending.pop()
                if node.type in ("parameter", "variable") and node.name in expected:
                    references.append(node)
                    for index, axis in zip(node.indices, expected[node.name]):
                        if index not in bound and (index in members.get(axis, ()) or (
                                axis not in members and NUMERIC_LABEL.fullmatch(index))):
                            literals[axis].add(index)
                elif node.type == "sum":
                    pending.append((node.expression, bound | {node.index}))
                elif node.type in ("binary", "comparison"):
                    pending.extend(((node.left, bound), (node.right, bound)))
            for node in references:
                axes = expected[node.name]
                if not node.indices and axes and all(len(literals[axis]) == 1 for axis in axes):
                    node.indices = [next(iter(literals[axis])) for axis in axes]

    def load_data_sources(self, source_name):
        if source_name not in self._tables:
            source = self._sources[source_name]
            path = self.base_dir / source.path
            try:
                if source.format == "csv":
                    table = pd.read_csv(path, dtype=str, keep_default_na=False)
                else:
                    table = pd.read_json(path, dtype=False, convert_dates=False)
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot read data source {source_name!r} at {path}: {error}") from error
            self._tables[source_name] = table
        return self._tables[source_name]

    def _rows(self, source_name, columns):
        table = self.load_data_sources(source_name)
        missing = set(columns) - set(table.columns)
        if missing:
            raise ValueError(f"Data source {source_name!r} is missing columns {sorted(missing)}.")
        return table[columns].itertuples(index=False, name=None)

    @staticmethod
    def _label(value):
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
            return str(int(value)) if value == int(value) else str(value)
        raise ValueError(f"Invalid external index label: {value!r}.")

    def _index_sets(self, names):
        return tuple(self._component(name) for name in names)

    def _component(self, name):
        return self.model.component(self._component_names[name])

    def _add_component(self, name, component):
        self.model.add_component(self._component_names[name], component)

    def _checked_key(self, raw_key, index_sets, name):
        if len(raw_key) != len(index_sets):
            raise ValueError(f"{name!r}: expected {len(index_sets)} indices, got {raw_key}.")
        for index, index_set in zip(raw_key, index_sets):
            if index not in index_set:
                set_name = self.model._nl2opt_names.get(index_set.name, index_set.name)
                raise ValueError(f"{name!r}: {index!r} is not in set {set_name!r}.")
        return raw_key

    def compile_sets(self):
        for item in self.problem.sets:
            elements = item.elements
            if item.data_source is not None:
                elements = dict.fromkeys(
                    self._label(value)
                    for (value,) in self._rows(item.data_source, [item.data_column])
                )
            self._add_component(item.name, pyo.Set(initialize=list(elements), dimen=1))

    def compile_parameters(self):
        for item in self.problem.parameters:
            index_sets = self._index_sets(item.index_sets)
            values = {}
            if item.data_source is None:
                rows = ((tuple(entry.indices), entry.value) for entry in item.values)
            else:
                rows = (
                    (tuple(self._label(index) for index in row[:-1]), row[-1])
                    for row in self._rows(item.data_source, item.data_columns)
                )
            for indices, raw_value in rows:
                key = self._checked_key(indices, index_sets, item.name)
                if key in values:
                    raise ValueError(f"Parameter {item.name!r} has duplicate values for {key}.")
                try:
                    value = float(raw_value)
                    if not isfinite(value):
                        raise ValueError
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Parameter {item.name!r} needs a finite number for {key}.") from error
                values[key] = value
            if not index_sets and not values:
                raise ValueError(f"Scalar parameter {item.name!r} requires exactly one value.")
            initializer = values if index_sets else values[()]
            # A table lists only the combinations that matter; as in GAMS, an absent
            # entry is 0. Inline values stay strict, where a gap is usually a forgotten number.
            default = {"default": 0} if index_sets and item.data_source is not None else {}
            self._add_component(item.name, pyo.Param(*index_sets, initialize=initializer, within=pyo.Reals,
                                                     **default))

    def compile_relations(self):
        for item in self.problem.relations:
            index_sets = self._index_sets(item.index_sets)
            pairs = dict.fromkeys(
                self._checked_key(tuple(map(self._label, row)), index_sets, item.name)
                for row in self._rows(item.data_source, item.data_columns)
            )
            self._add_component(item.name, pyo.Set(dimen=len(index_sets), initialize=list(pairs)))

    def compile_variables(self):
        for item in self.problem.variables:
            self._add_component(
                item.name, pyo.Var(*self._index_sets(item.index_sets), domain=DOMAINS[item.domain])
            )

    def _conditions_hold(self, conditions, context):
        for condition in conditions:
            left, right = (
                _comparable(context.get(term.name, term.name) if term.type == "index"
                            else pyo.value(self.compile_expression(term, context)))
                for term in (condition.left, condition.right))
            if isinstance(left, str) != isinstance(right, str):
                if condition.operator not in ("==", "!="):
                    label = left if isinstance(left, str) else right
                    raise ValueError(f"{condition.operator!r} compares numbers, but {label!r} is not a number.")
                holds = condition.operator == "!="
            else:
                holds = CONDITIONS[condition.operator](left, right)
            if not holds:
                return False
        return True

    def _count_work(self, where):
        self._work += 1
        if self._work > WORK_LIMIT:
            raise ValueError(
                f"building this model takes more than {WORK_LIMIT:,} steps ({where}). A filter over a "
                "full cross product of sets is too large; loop over the relation's rows instead "
                "(for (i,j) in R), and don't index a constraint by an alias its sum loops over again."
            )

    def _counted(self, elements, expression):
        for element in elements:
            self._count_work(f"at the sum over {expression.index} in {expression.index_set}")
            yield element

    def _sum_terms(self, expression, context):
        terms = self._counted(self._candidate_terms(expression, context), expression)
        if not expression.conditions:
            return terms
        return [element for element in terms
                if self._conditions_hold(expression.conditions, context | {expression.index: element})]

    def _candidate_terms(self, expression, context):
        relation_filter = expression.relation_filter
        if relation_filter is None:
            return self._component(expression.index_set)

        relation = self._component(relation_filter.relation)
        indices = relation_filter.indices
        if indices.count(expression.index) != 1:
            return (
                element for element in self._component(expression.index_set)
                if tuple((context | {expression.index: element}).get(index, index) for index in indices)
                in relation
            )

        # Index sparse relations by the already bound indices, once per projection.
        position = indices.index(expression.index)
        cache_key = (relation.name, position)
        if cache_key not in self._relation_groups:
            groups = defaultdict(list)
            for row in relation:
                key = row if isinstance(row, tuple) else (row,)
                groups[key[:position] + key[position + 1:]].append(key[position])
            self._relation_groups[cache_key] = groups
        bound = tuple(context.get(index, index) for index in indices if index != expression.index)
        return self._relation_groups[cache_key].get(bound, ())

    def compile_expression(self, expression, context=None):
        context = {} if context is None else context
        kind = expression.type
        if kind == "constant":
            return expression.value
        if kind in {"parameter", "variable"}:
            component = self._component(expression.name)
            keys = []
            for position, index in enumerate(expression.indices):
                lagged = LAGGED_INDEX.fullmatch(index)
                lookup = _lookup(index) if index not in context else None
                if lookup is not None:
                    axis = self._declared_sets[expression.name][position]
                    value = self.compile_expression(ParameterRef(name=lookup[0], indices=lookup[1]), context)
                    key = self._label(pyo.value(value))
                    if key not in self._component(axis):
                        raise ValueError(f"{expression.name}[{index}]: {index} is {key!r}, which is not a member "
                                         f"of set {axis!r}.")
                    keys.append(key)
                elif index not in context and lagged and lagged.group(1) in context:
                    ordered = self._component(self._declared_sets[expression.name][position])
                    place = ordered.ord(context[lagged.group(1)]) + int(lagged.group(2))
                    if not 1 <= place <= len(ordered):
                        return 0
                    keys.append(ordered.at(place))
                else:
                    # Validation accepted each other unbound index as a member of its set.
                    key = context.get(index, index)
                    if index not in context:
                        axis = self._declared_sets[expression.name][position]
                        if key not in self._component(axis):
                            raise ValueError(f"{expression.name}[{index}]: {index!r} is not a member of set {axis!r}.")
                    keys.append(key)
            return component[tuple(keys)] if keys else component
        if kind == "sum":
            return pyo.quicksum(
                self.compile_expression(expression.expression, context | {expression.index: element})
                for element in self._sum_terms(expression, context)
            )

        left = self.compile_expression(expression.left, context)
        right = self.compile_expression(expression.right, context)
        if kind == "binary":
            return ARITHMETIC[expression.operator](left, right)
        result = COMPARISONS[expression.operator](left, right)
        if isinstance(result, bool):
            return pyo.Constraint.Feasible if result else pyo.Constraint.Infeasible
        return result

    def compile_objective(self):
        try:
            expression = self.compile_expression(self.problem.objective.expression)
        except (ArithmeticError, KeyError, ValueError) as error:
            raise ValueError(f"Cannot compile objective: {error}") from error
        sense = pyo.minimize if self.problem.objective.sense == "minimize" else pyo.maximize
        self.model.objective = pyo.Objective(expr=expression, sense=sense)

    def compile_constraints(self):
        def make_rule(item):
            def rule(_model, *keys):
                try:
                    self._count_work(f"at the rows of constraint {item.name!r}")
                    context = dict(zip(item.indices, keys))
                    if item.conditions and not self._conditions_hold(item.conditions, context):
                        return pyo.Constraint.Skip
                    return self.compile_expression(item.expression, context)
                except (ArithmeticError, KeyError, ValueError) as error:
                    raise ValueError(f"Cannot compile constraint {item.name!r} at {keys}: {error}") from error
            return rule

        for item in self.problem.constraints:
            self._add_component(
                item.name, pyo.Constraint(*self._index_sets(item.index_sets), rule=make_rule(item))
            )
