import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

from src.compact_expressions import algebra_summary, expand_compact_expressions
from src.compiler import FormulationStructureError, PyomoCompiler
from src.formulation_review import FORMULATION_REVIEW_PROMPT
from src.parser import (
    COMPACT_DRAFT_TOKEN_LIMIT, HELPER_TOKEN_LIMIT, RETRY_INSTRUCTION, TYPED_DRAFT_TOKEN_LIMIT,
    _canonicalize_ollama_draft,
    _request_ollama, draft_response_format,
    generate_formulation, generate_with_model,
)
from src.schema import OptimizationProblem
from src.solver import solve_model


class CompactExpressionTest(unittest.TestCase):
    def test_generator_override_does_not_replace_the_planner_or_reviewer(self):
        plan = {"variables": [], "objective": "Minimize 4", "constraints": []}
        draft = {"name": "Fixed fee", "problem_type": "LP", "sets": [], "parameters": [],
                 "variables": [], "constraints": [], "objective": {"sense": "minimize", "expression": "4"}}
        with patch("src.parser._request_ollama", side_effect=map(json.dumps, [
            plan, draft, {"verdict": "accept", "findings": []},
        ])) as request:
            _, model = generate_with_model("Minimize a fixed fee of 4.", paths={}, model_name="stock",
                                           generator_model_name="tuned", review_formulation=True)
        self.assertEqual([call.kwargs["model_name"] for call in request.call_args_list], ["stock", "tuned", "stock"])
        self.assertEqual(solve_model(model)["objective"], 4)

    def test_compact_assignment_expands_and_solves_through_same_schema(self):
        draft = {
            "name": "Assignment", "problem_type": "MILP",
            "sets": [{"name": "jobs", "elements": ["J1", "J2"]},
                     {"name": "staff", "elements": ["S1", "S2"]}],
            "parameters": [{"name": "cost", "index_sets": ["jobs", "staff"], "values": [
                {"indices": [job, person], "value": value}
                for job, person, value in (("J1", "S1", 4), ("J1", "S2", 1), ("J2", "S1", 2), ("J2", "S2", 5))
            ]}],
            "variables": [{"name": "x", "domain": "binary", "index_sets": ["jobs", "staff"]}],
            "objective": {"sense": "minimize", "expression": "sum(cost[i,j] * x[i,j] for i in jobs for j in staff)"},
            "constraints": [
                {"name": "cover", "indices": ["i"], "index_sets": ["jobs"],
                 "expression": "sum(x[i,j] for j in staff) == 1"},
                {"name": "limit", "indices": ["j"], "index_sets": ["staff"],
                 "expression": "sum(x[i,j] for i in jobs) <= 1"},
            ],
        }

        def review(prompt, *, system_prompt):
            review_input = json.loads(prompt)
            reviewed = review_input["formulation"]
            self.assertNotIn("objective", reviewed)
            self.assertNotIn("constraints", reviewed)
            self.assertIn("cost[i,j] * x[i,j]", review_input["algebra"]["objective"])
            self.assertEqual(review_input["algebra"]["constraints"][0]["scope"], "i in jobs")
            self.assertIn(" = 1", review_input["algebra"]["constraints"][0]["expression"])
            return '{"verdict":"accept","findings":[]}'

        problem, model = generate_formulation(
            "Assign each job to a different person at minimum cost.", data_sources={}, catalog=[],
            request=lambda _: json.dumps(draft), review_request=review, attempts=1,
        )
        self.assertEqual(solve_model(model)["objective"], 3)
        self.assertEqual(problem.objective.expression.type, "sum")
        self.assertIsInstance(draft["objective"]["expression"], str)

    def test_filter_lowers_to_named_relation_and_ordered_aliases(self):
        expanded = expand_compact_expressions({
            "variables": [{"name": "x"}],
            "objective": {"expression": "-sum(x[i,j] for i in jobs for j in staff if (i,j) in allowed)"},
        })
        inner = expanded["objective"]["expression"]["right"]["expression"]
        self.assertEqual(inner["relation_filter"], {"relation": "allowed", "indices": ["i", "j"]})

    def test_unsupported_syntax_is_rejected_before_compilation(self):
        draft = {"constraints": [{"expression": "open('anything') == 1"}]}
        with self.assertRaisesRegex(ValueError, r"constraints\[0\]\.expression: function calls other than sum"):
            expand_compact_expressions(draft)

    def test_common_spellings_lower_to_the_same_tree(self):
        declarations = {"variables": [{"name": "x"}], "parameters": [{"name": "c"}]}
        canonical = "sum(c[i,j] * x[i,j] for i in A for j in B if (i,j) in R) == 1"
        expected = expand_compact_expressions({**declarations, "constraints": [{"expression": canonical}]})
        for spelling in ("sum(c[i,j] * x[i,j] for i in A, j in B if (i,j) in R) = 1",
                         "sum(c[i,j] * x[i,j] for i in A for j in B if (i,j) in R) = 1"):
            with self.subTest(spelling):
                actual = expand_compact_expressions({**declarations, "constraints": [{"expression": spelling}]})
                self.assertEqual(actual["constraints"], expected["constraints"])
        comma = expand_compact_expressions({**declarations, "objective": {"expression": "sum(x[i,j], i in A, j in B)"}})
        loops = expand_compact_expressions({**declarations, "objective": {"expression": "sum(x[i,j] for i in A for j in B)"}})
        self.assertEqual(comma["objective"], loops["objective"])
        for operator in ("<=", ">="):
            parsed = expand_compact_expressions({**declarations, "constraints": [{"expression": f"x[i,j] {operator} 1"}]})
            self.assertEqual(parsed["constraints"][0]["expression"]["operator"], operator)

    @staticmethod
    def _vehicles(constraints, problem_type="MILP"):
        return {
            "name": "Vehicles", "problem_type": problem_type,
            "sets": [{"name": "Vehicles", "elements": ["boat", "canoe"]}],
            "parameters": [{"name": "cap", "index_sets": ["Vehicles"], "values": [
                {"indices": ["boat"], "value": 10}, {"indices": ["canoe"], "value": 8}]}],
            "variables": [{"name": "n", "domain": "nonnegative_integer", "index_sets": ["Vehicles"]}],
            "objective": {"sense": "minimize", "expression": "sum(n[v] for v in Vehicles)"},
            "constraints": constraints,
        }

    def _solve(self, draft):
        problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
        model = PyomoCompiler(problem).compile()
        return problem, solve_model(model)["objective"]

    def test_inline_set_members_can_be_indexed_literally(self):
        # 10 boat + 8 canoe >= 36 with at least two canoes and at most as many boats as canoes.
        spellings = (
            ["sum(cap[v] * n[v] for v in Vehicles) >= 36", "n['canoe'] >= 2", "n[boat] <= n[canoe]"],
            ["sum(cap[v] * n[v] for v in Vehicles) >= 36", "sum(n[v] for v in Vehicles if v == 'canoe') >= 2",
             "sum(n[v] for v in Vehicles if 'boat' == v) <= n['canoe']"],
        )
        for expressions in spellings:
            constraints = [{"name": f"c{position}", "expression": text} for position, text in enumerate(expressions)]
            with self.subTest(expressions):
                self.assertEqual(self._solve(self._vehicles(constraints))[1], 4)

    def test_constraint_indices_that_cannot_vary_a_row_are_dropped(self):
        constraints = [
            # Rebound by the sum: one total, written once per vehicle.
            {"name": "demand", "indices": ["v"], "index_sets": ["Vehicles"],
             "expression": "sum(cap[v] * n[v] for v in Vehicles) >= 36"},
            # Never used: identical rows.
            {"name": "canoes", "indices": ["k"], "index_sets": ["Vehicles"], "expression": "n['canoe'] >= 2"},
            # A member named as the scope is that member.
            {"name": "ratio", "indices": ["boat"], "index_sets": ["Vehicles"], "expression": "n[boat] <= n[canoe]"},
        ]
        # The set's name declared as the alias while the expression uses another name.
        constraints.append({"name": "each", "indices": ["Vehicles"], "index_sets": ["Vehicles"],
                            "expression": "n[v] <= 9"})
        problem, objective = self._solve(self._vehicles(constraints, problem_type="LP"))
        self.assertEqual(objective, 4)
        self.assertEqual([item.indices for item in problem.constraints], [[], [], [], ["v"]])
        self.assertEqual(problem.problem_type, "MILP")

    def test_sum_terms_that_ignore_the_alias_and_empty_sets_are_rejected(self):
        replicated = self._vehicles([{"name": "c", "expression": "sum(n[v] + n['boat'] for v in Vehicles) >= 3"}])
        empty = self._vehicles([{"name": "c", "expression": "sum(n[v] for v in Vehicles) >= 3"}])
        empty["sets"].append({"name": "Slots", "elements": []})
        empty["variables"].append({"name": "y", "domain": "nonnegative_real", "index_sets": ["Slots"]})
        for draft, message in ((replicated, "does not use 'v', so it is added once per member"),
                               (empty, "'Slots' has no elements")):
            problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
            with self.subTest(message), self.assertRaisesRegex(FormulationStructureError, message):
                PyomoCompiler(problem).compile()
        # A constant term in a sum is a deliberate count, not a replicated decision.
        counted = self._vehicles([{"name": "c", "expression": "sum(n[v] + 1 for v in Vehicles) >= 6"}])
        self.assertEqual(self._solve(counted)[1], 4)

    def test_chained_bounds_and_spaced_names_are_accepted(self):
        draft = self._vehicles([
            {"name": "demand", "expression": "sum(Boat Capacity[v] * n[v] for v in Vehicles) >= 36"},
            {"name": "canoes", "expression": "2 <= n['canoe'] <= 3"},
        ])
        draft["parameters"][0]["name"] = "Boat Capacity"
        problem, objective = self._solve(draft)
        # 2 canoes (16) and 2 boats (20) carry 36.
        self.assertEqual(objective, 4)
        self.assertEqual([item.name for item in problem.constraints], ["demand", "canoes", "canoes_upper"])
        self.assertEqual(problem.parameters[0].name, "Boat_Capacity")

    def test_lagged_indices_follow_set_order_and_vanish_before_the_first_member(self):
        draft = {
            "name": "Fleet", "problem_type": "MILP",
            "sets": [{"name": "period", "elements": ["1", "2", "3"]}],
            "parameters": [{"name": "need", "index_sets": ["period"], "values": [
                {"indices": [p], "value": v} for p, v in (("1", 4), ("2", 2), ("3", 5))]}],
            "variables": [{"name": "fleet", "domain": "nonnegative_integer", "index_sets": ["period"]}],
            "objective": {"sense": "minimize", "expression": "sum(fleet[t] for t in period)"},
            "constraints": [
                {"name": "cover", "indices": ["t"], "index_sets": ["period"], "expression": "fleet[t] >= need[t]"},
                # At most one aircraft leaves between periods; before period 1 the lag is 0.
                {"name": "attrition", "indices": ["t"], "index_sets": ["period"],
                 "expression": "fleet[t] >= fleet[t-1] - 1"},
            ],
        }
        problem, objective = self._solve(draft)
        # Period 2 must keep 3 of period 1's 4, so 4 + 3 + 5.
        self.assertEqual(objective, 12)
        self.assertEqual(problem.constraints[1].expression.right.left.indices, ["t-1"])

    def test_mod_spelling_gets_the_linear_parity_hint(self):
        draft = {"variables": [{"name": "x"}], "constraints": [{"expression": "sum(x[i] for i in A) == 0 mod 2"}]}
        with self.assertRaisesRegex(ValueError, "integer variable k"):
            expand_compact_expressions(draft)

    @staticmethod
    def _periods(constraints):
        return {
            "name": "Fleet", "problem_type": "LP",
            "sets": [{"name": "periods", "elements": ["1", "2", "3", "4"]}],
            "parameters": [], "variables": [{"name": "x", "domain": "nonnegative_real", "index_sets": ["periods"]}],
            "objective": {"sense": "minimize", "expression": "sum(x[p] for p in periods)"},
            "constraints": constraints,
        }

    def test_index_conditions_select_rows_and_terms_before_solving(self):
        # From period 2 on, at least 2 aircraft; period 1 is free (0). Four spellings.
        for constraint in (
            {"name": "later", "expression": "x[p] >= 2 for p in periods if p > 1"},
            {"name": "later", "indices": ["p"], "index_sets": ["periods"], "expression": "x[p] >= 2 if p >= 2"},
            {"name": "later", "expression": "x[p] >= 2 for p in periods if p != '1' and p <= 4"},
            {"name": "later", "expression": "sum(x[q] for q in periods if q > 1 if q != p) >= 4 for p in periods if p > 1"},
        ):
            with self.subTest(constraint["expression"]):
                problem, objective = self._solve(self._periods([constraint]))
                self.assertEqual(objective, 6)
        self.assertIn("if (q > 1.0) if (q != p)", algebra_summary(problem.model_dump())["constraints"][0]["expression"])

    def test_an_oversized_cross_product_stops_with_a_hint(self):
        # The objective (4 periods) and four rows that each loop over all four periods: 4 + 4 + 16 = 24 steps.
        draft = self._periods([{"name": "pair", "expression": "sum(x[q] for q in periods if q != p) >= 1 for p in periods"}])
        problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
        with patch("src.compiler.WORK_LIMIT", 24):
            PyomoCompiler(problem).compile()
        with patch("src.compiler.WORK_LIMIT", 23), self.assertRaisesRegex(ValueError, r"more than 23 steps .*for \(i,j\) in R"):
            PyomoCompiler(problem).compile()

    def test_a_data_value_can_be_compared_with_an_index(self):
        # A flow network whose edges name their end nodes by number: 1 -> 2 -> 3 and 1 -> 3.
        draft = {
            "name": "Flow", "problem_type": "LP",
            "sets": [{"name": "node", "elements": ["1", "2", "3"]}, {"name": "edge", "elements": ["a", "b", "c"]}],
            "parameters": [
                {"name": name, "index_sets": ["edge"], "values": [
                    {"indices": [edge], "value": value} for edge, value in zip("abc", values)]}
                for name, values in (("source", (1, 2, 1)), ("target", (2, 3, 3)), ("cost", (1, 1, 5)))
            ] + [{"name": "supply", "index_sets": ["node"], "values": [
                {"indices": [node], "value": value} for node, value in zip("123", (1, 0, -1))]}],
            "variables": [{"name": "f", "domain": "nonnegative_real", "index_sets": ["edge"]}],
            "objective": {"sense": "minimize", "expression": "sum(cost[e] * f[e] for e in edge)"},
            "constraints": [{"name": "balance", "expression":
                "sum(f[e] for e in edge if source[e] == n) - sum(f[e] for e in edge if target[e] == n) "
                "== supply[n] for n in node"}],
        }
        self.assertEqual(self._solve(draft)[1], 2)

    @staticmethod
    def _packages(gate, owner=("1", "1", "2")):
        # Options a and b need package 1, c needs package 2; at most one package is signed.
        return {
            "name": "Packages", "problem_type": "MILP",
            "sets": [{"name": "package", "elements": ["1", "2"]}, {"name": "option", "elements": ["a", "b", "c"]}],
            "parameters": [
                {"name": "owner", "index_sets": ["option"], "values": [
                    {"indices": [option], "value": float(package)} for option, package in zip("abc", owner)]},
                {"name": "profit", "index_sets": ["option"], "values": [
                    {"indices": [option], "value": value} for option, value in zip("abc", (5, 4, 3))]}],
            "variables": [{"name": "x", "domain": "binary", "index_sets": ["package"]},
                          {"name": "y", "domain": "binary", "index_sets": ["option"]}],
            "objective": {"sense": "maximize", "expression": "sum(profit[o] * y[o] for o in option)"},
            "constraints": [{"name": "one", "expression": "sum(x[p] for p in package) <= 1"},
                            {"name": "gate", "expression": gate}],
        }

    def test_a_lookup_index_reads_the_member_a_parameter_names(self):
        problem, objective = self._solve(self._packages("y[o] <= x[owner[o]] for o in option"))
        self.assertEqual(objective, 9)
        self.assertEqual(problem.constraints[1].expression.right.indices, ["owner[o]"])
        with self.assertRaisesRegex(ValueError, r"owner\[o\] is '7', which is not a member of set 'package'"):
            self._solve(self._packages("y[o] <= x[owner[o]] for o in option", owner=("1", "7", "2")))
        with self.assertRaisesRegex(ValueError, "cannot depend on the decision variable 'y'"):
            self._solve(self._packages("y[o] <= x[y[o]] for o in option"))
        # A row's column, x[o.owner], is the same lookup.
        self.assertEqual(self._solve(self._packages("y[o] <= x[o.owner] for o in option"))[1], 9)
        with self.assertRaisesRegex(ValueError, "Unknown parameter 'nothing'"):
            self._solve(self._packages("y[o] <= x[o.nothing] for o in option"))

    def test_index_conditions_are_checked(self):
        cases = (
            ("x[p] >= 2 for p in periods if x[p] > 1", "cannot depend on a decision variable"),
            ("x[p] >= 2 for p in periods if p > 1 or p < 3", "'or' and 'not' are not supported"),
        )
        for expression, message in cases:
            with self.subTest(expression), self.assertRaisesRegex(ValueError, message):
                expand_compact_expressions(self._periods([{"name": "c", "expression": expression}]))
        draft = self._periods([{"name": "c", "expression": "x[p] >= 2 for p in periods if p != 'q'"}])
        with self.assertRaisesRegex(ValueError, "'q', which is neither a bound alias nor a member"):
            PyomoCompiler(OptimizationProblem.model_validate(expand_compact_expressions(draft))).compile()
        draft = self._vehicles([{"name": "c", "expression": "n[v] >= 1 for v in Vehicles if v > 1"}])
        with self.assertRaisesRegex(ValueError, "'>' compares numbers, but 'boat' is not a number"):
            PyomoCompiler(OptimizationProblem.model_validate(expand_compact_expressions(draft))).compile()

    def test_a_constraint_without_a_comparison_is_named(self):
        draft = {"sets": [{"name": "A", "elements": ["a"]}], "variables": [{"name": "x", "index_sets": ["A"]}],
                 "constraints": [{"expression": "sum(x[i] for i in A)"}]}
        with self.assertRaisesRegex(ValueError, r"constraints\[0\].expression: a constraint compares two sides"):
            expand_compact_expressions(draft)

    def test_text_only_drafts_cap_inline_set_enumeration(self):
        for declared in (False, True):
            elements = draft_response_format(True, declared_data=declared)["$defs"]["SetDefinition"]
            self.assertLessEqual(elements["properties"]["elements"]["maxItems"], 50)

    def test_unknown_literal_index_is_named_in_the_error(self):
        draft = self._vehicles([{"name": "c", "expression": "n['truck'] >= 1"}])
        problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
        with self.assertRaisesRegex(FormulationStructureError, r"\['truck'\] are neither bound aliases nor members"):
            PyomoCompiler(problem).compile()

    def test_bare_reference_takes_the_one_member_its_constraint_names(self):
        # n['boat'] >= cap can only mean cap['boat'] (10); 10 boats beat any canoe mix only if forced.
        problem, objective = self._solve(self._vehicles([{"name": "c", "expression": "n['boat'] >= cap"}]))
        self.assertEqual(problem.constraints[0].expression.right.indices, ["boat"])
        self.assertEqual(objective, 10)

    def test_missing_index_error_shows_a_member_or_alias_spelling(self):
        draft = self._vehicles([{"name": "c", "expression": "n['boat'] + n['canoe'] >= cap"}])
        problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
        with self.assertRaisesRegex(FormulationStructureError, r"name a single member, e\.g\. cap\[boat\]"):
            PyomoCompiler(problem).compile()

    def test_numeric_members_of_a_data_backed_set_are_literals(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "periods.csv").write_text("period,balance\n1,60\n2,0\n3,0\n", encoding="utf-8")
            draft = {
                "name": "Fleet", "problem_type": "MILP",
                "sets": [{"name": "period", "data_source": "periods", "data_column": "period"}],
                "parameters": [{"name": "balance", "index_sets": ["period"], "data_source": "periods",
                                "data_columns": ["period", "balance"]}],
                "variables": [{"name": "fleet", "domain": "nonnegative_integer", "index_sets": ["period"]}],
                "data_sources": [{"name": "periods", "path": "periods.csv", "format": "csv"}],
                "objective": {"sense": "minimize", "expression": "sum(fleet[t] for t in period)"},
                "constraints": [
                    # A numeric "alias" is the member itself, and balance takes that member.
                    {"name": "initial", "indices": ["1"], "index_sets": ["period"],
                     "expression": "fleet[1] == balance"},
                    {"name": "missing", "expression": "fleet[7] >= 0"},
                ],
            }
            problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
            with self.assertRaisesRegex(ValueError, r"\['7'\] are neither bound aliases nor members of the set"):
                PyomoCompiler(problem, base_dir=Path(directory)).compile()
            draft["constraints"].pop()
            problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
            model = PyomoCompiler(problem, base_dir=Path(directory)).compile()
            self.assertEqual(problem.constraints[0].indices, [])
            self.assertEqual(solve_model(model)["objective"], 60)

    def test_text_members_of_a_data_backed_set_are_literals(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "coef.csv").write_text(
                "group,period,coef\nMinProd,1,1\nMinProd,2,1\nResource,1,2\nResource,2,3\n", encoding="utf-8")
            Path(directory, "periods.csv").write_text("period,need\n1,4\n2,6\n", encoding="utf-8")
            draft = {
                "name": "Groups", "problem_type": "LP",
                "sets": [{"name": "group", "data_source": "coef", "data_column": "group"},
                         {"name": "period", "data_source": "periods", "data_column": "period"}],
                "parameters": [{"name": "coef", "index_sets": ["group", "period"], "data_source": "coef",
                                "data_columns": ["group", "period", "coef"]},
                               {"name": "need", "index_sets": ["period"], "data_source": "periods",
                                "data_columns": ["period", "need"]}],
                "variables": [{"name": "x", "domain": "nonnegative_real", "index_sets": ["period"]}],
                "data_sources": [{"name": "coef", "path": "coef.csv", "format": "csv"},
                                 {"name": "periods", "path": "periods.csv", "format": "csv"}],
                "objective": {"sense": "minimize", "expression": "sum(coef['Resource', t] * x[t] for t in period)"},
                "constraints": [{"name": "cover", "indices": ["t"], "index_sets": ["period"],
                                 "expression": "coef[MinProd, t] * x[t] >= need[t]"}],
            }
            problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
            model = PyomoCompiler(problem, base_dir=Path(directory)).compile()
            # 2 * 4 + 3 * 6
            self.assertEqual(solve_model(model)["objective"], 26)
            draft["objective"]["expression"] = "sum(coef['Resorce', t] * x[t] for t in period)"
            problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
            with self.assertRaisesRegex(FormulationStructureError, r"\['Resorce', 't'\] bound to \[None"):
                PyomoCompiler(problem, base_dir=Path(directory)).compile()

    def test_entries_absent_from_a_data_table_are_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "periods.csv").write_text("period\n1\n2\n3\n", encoding="utf-8")
            Path(directory, "bonus.csv").write_text("period,bonus\n2,5\n", encoding="utf-8")
            draft = {
                "name": "Sparse", "problem_type": "LP",
                "sets": [{"name": "period", "data_source": "periods", "data_column": "period"}],
                "parameters": [{"name": "bonus", "index_sets": ["period"], "data_source": "bonus",
                                "data_columns": ["period", "bonus"]}],
                "variables": [{"name": "x", "domain": "nonnegative_real", "index_sets": ["period"]}],
                "data_sources": [{"name": "periods", "path": "periods.csv", "format": "csv"},
                                 {"name": "bonus", "path": "bonus.csv", "format": "csv"}],
                "objective": {"sense": "minimize", "expression": "sum(x[t] for t in period)"},
                "constraints": [{"name": "floor", "indices": ["t"], "index_sets": ["period"],
                                 "expression": "x[t] >= bonus[t]"}],
            }
            problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
            model = PyomoCompiler(problem, base_dir=Path(directory)).compile()
            self.assertEqual(solve_model(model)["objective"], 5)

    def test_loops_over_a_relation_become_filtered_sums(self):
        known = {"R": ("relation", ["I", "J"])}
        declarations = {"variables": [{"name": "x"}, {"name": "y"}], "parameters": [{"name": "cost"}]}
        pairs = {"type": "sum", "index": "i", "index_set": "I", "expression": {
            "type": "sum", "index": "j", "index_set": "J",
            "relation_filter": {"relation": "R", "indices": ["i", "j"]},
            "expression": {"type": "binary", "operator": "*",
                           "left": {"type": "parameter", "name": "cost", "indices": ["i", "j"]},
                           "right": {"type": "variable", "name": "x", "indices": ["i", "j"]}}}}
        for text in ("sum(cost[i,j] * x[i,j] for (i,j) in R) <= 5", "sum(cost[i,j] * x[i,j] for i, j in R) <= 5",
                     "sum(cost[i,j] * x[i,j] for i for j in R) <= 5", "sum(cost[i][j] * x[i,j] for (i,j) in R) <= 5"):
            with self.subTest(text):
                expanded = expand_compact_expressions({**declarations, "constraints": [{"expression": text}]}, known)
                self.assertEqual(expanded["constraints"][0]["expression"]["left"], pairs)
        # R[i] lists the j paired with a given i.
        sliced = expand_compact_expressions({**declarations, "constraints": [
            {"indices": ["i"], "index_sets": ["I"], "expression": "sum(x[i,j] for j in R[i]) <= 1"}]}, known)
        self.assertEqual(sliced["constraints"][0]["expression"]["left"], {
            "type": "sum", "index": "j", "index_set": "J",
            "relation_filter": {"relation": "R", "indices": ["i", "j"]},
            "expression": {"type": "variable", "name": "x", "indices": ["i", "j"]}})
        for text, message in (("sum(x[i] for i in R) <= 1", r"loop over all of them, e\.g\. for \(a0, a1\) in R"),
                              ("R[i,j] <= 1", "is a relation, not a value")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                expand_compact_expressions({**declarations, "constraints": [{"expression": text}]}, known)

    def test_relation_indices_follow_their_sets_and_filters_find_a_free_sum(self):
        known = {"options": ("relation", ["option", "package"]), "packages": ("relation", ["package", "client"])}
        draft = {"variables": [{"name": "y", "index_sets": ["option"]}], "parameters": [], "constraints": [{
            "indices": ["client"], "index_sets": ["client"],
            # Aliases named after their sets, in the other order, with a slice filter on the outer alias.
            "expression": "sum(y[option] for (package, option) in options if package in packages[client]) <= 1"}]}
        left = expand_compact_expressions(draft, known)["constraints"][0]["expression"]["left"]
        self.assertEqual(left, {
            "type": "sum", "index": "package", "index_set": "package",
            "relation_filter": {"relation": "packages", "indices": ["package", "client"]},
            "expression": {"type": "sum", "index": "option", "index_set": "option",
                           "relation_filter": {"relation": "options", "indices": ["option", "package"]},
                           "expression": {"type": "variable", "name": "y", "indices": ["option"]}}})

    def test_a_loop_without_a_set_takes_it_from_the_declaration_it_indexes(self):
        draft = {"variables": [{"name": "assign", "index_sets": ["Orders", "Chassis"]}], "parameters": [],
                 "constraints": [{"indices": ["order"], "index_sets": ["Orders"],
                                  "expression": "sum(assign[order, chassis] for chassis) == 1"}]}
        left = expand_compact_expressions(draft)["constraints"][0]["expression"]["left"]
        self.assertEqual((left["index"], left["index_set"]), ("chassis", "Chassis"))
        draft["constraints"][0]["expression"] = "sum(z for chassis) == 1"
        draft["variables"].append({"name": "z"})
        with self.assertRaisesRegex(ValueError, "state the set of each loop"):
            expand_compact_expressions(draft)

    def test_filters_on_decisions_and_nonlinear_functions_are_explained(self):
        declarations = {"variables": [{"name": "x"}, {"name": "t"}], "parameters": [{"name": "r"}]}
        for expression, message in (
            ("sum(r[i] for i in A if x[i] == 1) <= 3", "cannot depend on a decision variable"),
            ("min(t[q] for q in Q) >= 2", r"min\(\.\.\.\) is not linear\. Introduce a variable z"),
        ):
            with self.subTest(expression), self.assertRaisesRegex(ValueError, message):
                expand_compact_expressions({**declarations, "constraints": [{"expression": expression}]})

    def test_unsupported_constructs_name_their_linear_replacement(self):
        declarations = {"variables": [{"name": "x"}], "parameters": [{"name": "r"}]}
        for expression, message in (
            ("sum(x[i] for i in A) % 2 == r", "integer variable k"),
            ("x ** 2 <= 4", "powers"),
            ("x <= 1 and x >= 0", "'and'"),
            ("x > 2", r"strict .* lhs >= rhs \+ 1"),
            ("sum(x[i] for i in A if r[i] == 1 or r[i] == 2) <= 3", r"'or' and 'not' are not filters.*multiply"),
            ("sum(x[s] * s for s in A) <= 3", r"'s' is a set member label, not a number"),
            ("x <= rr", r"unknown variable or parameter 'rr'; did you mean 'r'\?"),
            ("x <= budget", r"'budget'; declare it, e\.g\. a scalar parameter"),
        ):
            with self.subTest(expression), self.assertRaisesRegex(ValueError, message):
                expand_compact_expressions({**declarations, "constraints": [{"expression": expression}]})

    def test_trailing_for_clause_states_the_constraint_scope(self):
        declarations = {"variables": [{"name": "x"}]}
        expanded = expand_compact_expressions({**declarations, "constraints": [
            {"name": "once", "expression": "sum(x[i,j] for j in B) == 1 for i in A"},
            {"name": "same", "indices": ["i"], "index_sets": ["A"], "expression": "x[i,j] <= 1 for i in A"},
        ]})
        once, same = expanded["constraints"]
        self.assertEqual((once["indices"], once["index_sets"]), (["i"], ["A"]))
        self.assertEqual(once["expression"]["operator"], "=")
        self.assertEqual(same["expression"]["operator"], "<=")
        # A sum's own loops are not a scope, and a conflicting scope is reported.
        inner = expand_compact_expressions({**declarations, "objective": {"expression": "sum(x[i] for i in A)"}})
        self.assertEqual(inner["objective"]["expression"]["index_set"], "A")
        with self.assertRaisesRegex(ValueError, "differs from indices"):
            expand_compact_expressions({**declarations, "constraints": [
                {"indices": ["k"], "index_sets": ["C"], "expression": "x[i] <= 1 for i in A"}]})

    def test_bracketed_declaration_names_are_reduced_to_the_symbol(self):
        draft = {"variables": [{"name": "x[i,j]", "index_sets": ["A", "B"], "domain": "binary"},
                               {"name": "y", "index_sets": [], "domain": "binary"}],
                 "parameters": [{"name": "cost[i]", "index_sets": [], "values": []}]}
        canonical = json.loads(_canonicalize_ollama_draft(json.dumps(draft), []))
        self.assertEqual([item["name"] for item in canonical["variables"]], ["x", "y"])
        self.assertEqual(canonical["parameters"][0]["name"], "cost")

    def test_invalid_compact_draft_retry_stays_compact_with_a_syntax_hint(self):
        draft = {"name": "Fixed fee", "problem_type": "LP", "sets": [], "parameters": [],
                 "variables": [], "constraints": [],
                 "objective": {"sense": "minimize", "expression": "cost +"}}
        repaired = {**draft, "objective": {"sense": "minimize", "expression": "4"}}
        prompts = []

        def request(prompt):
            prompts.append(prompt)
            return json.dumps(draft if len(prompts) == 1 else repaired)

        _, model = generate_formulation(
            "Minimize a fixed fee of 4.", data_sources={}, catalog=[], request=request,
            review_request=lambda *args, **kwargs: '{"verdict":"accept","findings":[]}',
            modeling_plan={"objective": "stale tentative plan"},
        )
        self.assertEqual(solve_model(model)["objective"], 4)
        self.assertNotIn("SumExpression", json.loads(prompts[0])["formulation_schema"]["$defs"])
        retry_context = json.loads(prompts[1].splitlines()[0])
        self.assertIn("compact_expression_syntax", retry_context)
        self.assertNotIn("modeling_plan", retry_context)
        feedback = json.loads(prompts[1].splitlines()[-1])
        self.assertIn("compact_expression_syntax", feedback["expression_syntax"])
        self.assertNotIn("expression_format", feedback)
        self.assertIn("column", feedback["validation_error"])

    def test_compact_provider_request_has_a_generation_token_budget(self):
        with patch("src.parser.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"message":{"content":"{}"}}'
            _request_ollama('{"compact_expression_syntax":"sum"}', model_name="local", timeout=1)
            _request_ollama('{"formulation_schema":{}}', model_name="local", timeout=1)
            _request_ollama(f'{{"formulation_schema":{{}}}}\n{RETRY_INSTRUCTION}.\n{{}}', model_name="local",
                            timeout=1)
            _request_ollama("{}", model_name="local", timeout=1, system_prompt="Plan.")
            _request_ollama("{}", model_name="local", timeout=1, system_prompt=FORMULATION_REVIEW_PROMPT)
            _request_ollama('{"compact_expression_syntax":"sum"}', model_name="qwen3.5:35b-a3b", timeout=1)

        compact, standard, retry, other, review, long = [json.loads(call.args[2])
                                                         for call in connection.return_value.request.call_args_list]
        self.assertEqual((compact["options"]["num_ctx"], long["options"]["num_ctx"]), (8192, 16384))
        self.assertEqual(long["options"]["num_predict"], 2 * COMPACT_DRAFT_TOKEN_LIMIT)
        # A reviewer's reply is held to its verdict schema and a length cap.
        self.assertEqual(review["format"]["properties"]["verdict"]["enum"], ["accept", "revise", "clarify"])
        self.assertEqual(review["options"]["num_predict"], HELPER_TOKEN_LIMIT)
        # The longest allowed review (at about 3 characters a token) fits that budget.
        finding = review["format"]["$defs"]["Discrepancy"]["properties"]
        longest = review["format"]["properties"]["findings"]["maxItems"] * sum(
            field["maxLength"] for field in finding.values())
        self.assertLess(longest / 3, HELPER_TOKEN_LIMIT)
        self.assertEqual(compact["options"]["num_predict"], COMPACT_DRAFT_TOKEN_LIMIT)
        self.assertEqual(standard["options"]["num_predict"], TYPED_DRAFT_TOKEN_LIMIT)
        self.assertEqual(compact["format"], draft_response_format(compact=True))
        self.assertEqual(standard["format"], draft_response_format(compact=False))
        self.assertEqual(retry["format"], draft_response_format(compact=False, allow_clarification=False))
        self.assertEqual((other["format"], other["options"].get("num_predict")), ("json", None))

    def test_a_server_error_is_retried_once(self):
        # A crashed model runner answers 500 while Ollama reloads it.
        with patch("src.parser.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            type(response).status = PropertyMock(side_effect=[500, 200])
            response.read.return_value = b'{"message":{"content":"ok"}}'
            self.assertEqual(_request_ollama("{}", model_name="local", timeout=1, system_prompt="Plan."), "ok")
        with patch("src.parser.HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 500
            with self.assertRaisesRegex(RuntimeError, r"HTTP 500"):
                _request_ollama("{}", model_name="local", timeout=1, system_prompt="Plan.")
            self.assertEqual(connection.return_value.request.call_count, 2)

    def test_draft_response_format_states_indices_and_limits_clarification(self):
        typed, compact = draft_response_format(compact=False), draft_response_format(compact=True)
        for name in ("Constant", "ParameterRef", "VariableRef", "BinaryExpression", "SumExpression",
                     "ComparisonExpression"):
            self.assertIn("type", typed["$defs"][name]["required"])
        self.assertIn("indices", typed["$defs"]["ParameterRef"]["required"])
        self.assertEqual(compact["$defs"]["Constraint"]["required"], ["name", "index_sets", "indices", "expression"])
        self.assertEqual(typed["$defs"]["SetDefinition"]["required"], ["name"])
        self.assertNotIn("SumExpression", compact["$defs"])
        for schema in (typed, compact):
            problem, clarification = schema["anyOf"]
            self.assertEqual(problem["title"], "OptimizationProblem")
            self.assertEqual(clarification["required"], ["clarification"])
        declared = draft_response_format(compact=True, declared_data=True)["anyOf"][0]
        self.assertNotIn("relations", declared["properties"])
        self.assertNotIn("data_sources", declared["properties"])
        definitions = draft_response_format(compact=True, declared_data=True)["$defs"]
        self.assertNotIn("data_source", definitions["SetDefinition"]["properties"])
        self.assertEqual(definitions["SetDefinition"]["properties"]["elements"]["maxItems"], 20)
        self.assertEqual(definitions["ParameterDefinition"]["properties"]["index_sets"]["maxItems"], 0)
        self.assertNotIn("data_columns", definitions["ParameterDefinition"]["properties"])
        retry = draft_response_format(compact=True, allow_clarification=False)
        self.assertNotIn("anyOf", retry)
        self.assertEqual(retry["title"], "OptimizationProblem")
        # The published schema and its validator keep their defaults.
        self.assertNotIn("type", OptimizationProblem.model_json_schema()["$defs"]["Constant"]["required"])
