from collections import defaultdict
from math import isfinite
from numbers import Real
from operator import add, eq, ge, le, mul, sub, truediv
from pathlib import Path

import pandas as pd
from pyomo import environ as pyo

if __package__:
    from .schema import OptimizationProblem
else:
    from schema import OptimizationProblem


DOMAINS = {
    "real": pyo.Reals,
    "nonnegative_real": pyo.NonNegativeReals,
    "integer": pyo.Integers,
    "nonnegative_integer": pyo.NonNegativeIntegers,
    "binary": pyo.Binary,
}
ARITHMETIC = {"+": add, "-": sub, "*": mul, "/": truediv}
COMPARISONS = {"<=": le, ">=": ge, "=": eq}


class FormulationStructureError(ValueError):
    """A formulation error detected before any data rows are read."""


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

    def compile(self):
        self.model = pyo.ConcreteModel()
        self.model._nl2opt_names = {}
        self._tables.clear()
        self._relation_groups.clear()
        self._component_names.clear()
        try:
            self._validate()
        except ValueError as error:
            raise FormulationStructureError(str(error)) from error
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
            raise ValueError("An LP cannot declare integer or binary variables; use MILP.")

        def check_reference(kind, name, indices, indices_by_name, scope):
            if name not in indices_by_name:
                raise ValueError(f"Unknown {kind} {name!r}.")
            actual_sets = [scope.get(index) for index in indices]
            expected_sets = indices_by_name[name]
            if actual_sets != expected_sets:
                raise ValueError(
                    f"{kind.capitalize()} {name!r} needs indices over {expected_sets}; "
                    f"got {indices} bound to {actual_sets}."
                )

        def depends_on_variables(expression, scope):
            kind = expression.type
            if kind == "constant":
                return False
            if kind == "parameter":
                check_reference(kind, expression.name, expression.indices, parameters, scope)
                return False
            if kind == "variable":
                check_reference(kind, expression.name, expression.indices, variables, scope)
                return True
            if kind == "binary":
                left = depends_on_variables(expression.left, scope)
                right = depends_on_variables(expression.right, scope)
                if expression.operator == "*" and left and right:
                    raise ValueError("Nonlinear multiplication: both operands depend on decision variables.")
                if expression.operator == "/" and right:
                    raise ValueError("Nonlinear division: the denominator depends on decision variables.")
                return left or right
            if kind == "sum":
                if expression.index_set not in set_names:
                    raise ValueError(f"Summation uses unknown set {expression.index_set!r}.")
                nested = {**scope, expression.index: expression.index_set}
                relation = expression.relation_filter
                if relation is not None:
                    check_reference("relation", relation.relation, relation.indices, relations, nested)
                return depends_on_variables(expression.expression, nested)
            raise ValueError("Comparisons belong at the root of a constraint, not inside arithmetic.")

        try:
            depends_on_variables(problem.objective.expression, {})
        except ValueError as error:
            raise ValueError(f"Objective: {error}") from error
        for item in problem.constraints:
            if len(item.indices) != len(item.index_sets) or len(set(item.indices)) != len(item.indices):
                raise ValueError(f"Constraint {item.name!r} requires one distinct index per index set.")
            if item.expression.operator not in COMPARISONS:
                raise ValueError(f"Constraint {item.name!r}: use <=, >=, or =; strict inequalities are not supported.")
            scope = dict(zip(item.indices, item.index_sets))
            try:
                depends_on_variables(item.expression.left, scope)
                depends_on_variables(item.expression.right, scope)
            except ValueError as error:
                raise ValueError(f"Constraint {item.name!r}: {error}") from error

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
            self._add_component(item.name, pyo.Param(*index_sets, initialize=initializer, within=pyo.Reals))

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

    def _sum_terms(self, expression, context):
        relation_filter = expression.relation_filter
        if relation_filter is None:
            return self._component(expression.index_set)

        relation = self._component(relation_filter.relation)
        indices = relation_filter.indices
        if indices.count(expression.index) != 1:
            return (
                element for element in self._component(expression.index_set)
                if tuple((context | {expression.index: element})[index] for index in indices)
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
        bound = tuple(context[index] for index in indices if index != expression.index)
        return self._relation_groups[cache_key].get(bound, ())

    def compile_expression(self, expression, context=None):
        context = {} if context is None else context
        kind = expression.type
        if kind == "constant":
            return expression.value
        if kind in {"parameter", "variable"}:
            component = self._component(expression.name)
            indices = tuple(context[index] for index in expression.indices)
            return component[indices] if indices else component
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
                    return self.compile_expression(item.expression, dict(zip(item.indices, keys)))
                except (ArithmeticError, KeyError, ValueError) as error:
                    raise ValueError(f"Cannot compile constraint {item.name!r} at {keys}: {error}") from error
            return rule

        for item in self.problem.constraints:
            self._add_component(
                item.name, pyo.Constraint(*self._index_sets(item.index_sets), rule=make_rule(item))
            )
