import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pandas import DataFrame

from src.data_symbols import _key, infer_data_symbols
from src.parser import (
    MODELING_PLAN_PROMPT, SYSTEM_PROMPT, _source_catalog, generate_formulation, generate_with_model,
)
from src.solver import solve_model
from src.wide_tables import WIDE_TABLE_PROMPT


ACCEPT = json.dumps({"verdict": "accept", "findings": []})


def write_assignment_tables(root):
    """Two tasks, two agents; the cheapest feasible assignment costs 3."""
    files = {
        "tasks": "task_id,demand\nT1,1\nT2,1\n",
        "agents": "agent_id,capacity\nA,1\nB,1\n",
        "cost": "task_id,agent_id,cost\nT1,A,4\nT1,B,1\nT2,A,2\nT2,B,5\n",
        "resource": "task_id,agent_id,resource\nT1,A,1\nT1,B,1\nT2,A,1\nT2,B,1\n",
        "eligible": "task_id,agent_id\nT1,B\nT2,A\n",
        "settings": "budget,penalty\n10,2\n",
    }
    paths = {}
    for name, content in files.items():
        paths[name] = root / f"{name}.csv"
        paths[name].write_text(content, encoding="utf-8")
    return paths


def assignment_symbols(root):
    sources, catalog = _source_catalog(write_assignment_tables(root))
    symbols = infer_data_symbols({name: source.path for name, source in sources.items()}, catalog,
                                 {"limits": {"max_cost": 37.0}})
    return sources, catalog, symbols


class KeyDetectionTest(unittest.TestCase):
    def test_keys_for_common_and_awkward_layouts(self):
        cases = [
            ("numeric key without an id name", {"period": ["1", "2"], "demand": ["5", "6"]}, ["period"]),
            ("composite numeric prefix", {"shift": ["1", "1", "2"], "state": ["0", "1", "0"],
                                          "cost": ["5", "6", "7"]}, ["shift", "state"]),
            ("identifier beside a text label", {"item_id": ["a", "b"], "name": ["Apple", "Bread"],
                                                "price": ["1", "2"]}, ["item_id"]),
            ("key after a value column", {"price": ["3", "3"], "sku": ["s1", "s2"]}, ["sku"]),
            ("camel-case identifier", {"productID": ["x1", "x2"], "M1": ["3", "4"]}, ["productID"]),
            ("text edge list", {"from": ["a", "a", "b"], "to": ["b", "c", "c"], "dist": ["1", "2", "3"]},
             ["from", "to"]),
            ("'paid' is not an identifier", {"order": ["o1", "o2"], "paid": ["1", "0"]}, ["order"]),
            ("single row of scalars", {"budget": ["10"], "penalty": ["2"]}, []),
            ("no unique key", {"a": ["1", "1"], "b": ["2", "2"]}, None),
            ("composite identifiers", {"pairing_id": ["1", "1", "2"], "flight_id": ["a", "b", "a"]},
             ["pairing_id", "flight_id"]),
            ("text attribute of a labelled row", {"task_code": ["a", "b"], "task_description": ["cut", "lay"],
                                                  "rate": ["30", "40"]}, ["task_code"]),
        ]
        for label, columns, expected in cases:
            with self.subTest(label):
                self.assertEqual(_key(DataFrame(columns)), expected)
        # A table's own identifier is its key; other identifiers refer to other tables.
        linked = DataFrame({"option_id": ["0", "1"], "package_id": ["0", "0"], "profit": ["5", "6"]})
        self.assertEqual(_key(linked, "options"), ["option_id"])
        # Without that naming, uniqueness of one column in this sample is not evidence.
        self.assertEqual(_key(linked, "deadlines"), ["option_id", "package_id"])

    def test_keyword_columns_become_valid_names_and_unkeyed_tables_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "edges.csv").write_text("from,to,dist\na,b,1\na,c,2\nb,c,3\n", encoding="utf-8")
            (root / "log.csv").write_text("a,b\n1,2\n1,2\n", encoding="utf-8")
            sources, catalog = _source_catalog({"edges": root / "edges.csv", "log": root / "log.csv"})
            symbols = infer_data_symbols({name: source.path for name, source in sources.items()}, catalog)
        # Known limitation: the two ends of an edge become separate sets.
        self.assertEqual(set(symbols.summary["sets"]), {"from_", "to"})
        self.assertEqual(symbols.summary["parameters"]["dist"]["index_sets"], ["from_", "to"])
        self.assertEqual(symbols.summary["tables_without_a_unique_key"], ["log"])

    def test_foreign_identifiers_become_a_relation_not_an_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "packages.csv").write_text("package_id,client_id\n0,0\n1,0\n2,1\n", encoding="utf-8")
            (root / "options.csv").write_text("option_id,package_id,profit\n0,0,5\n1,0,6\n2,2,7\n",
                                              encoding="utf-8")
            paths = {"packages": root / "packages.csv", "options": root / "options.csv"}
            sources, catalog = _source_catalog(paths)
            symbols = infer_data_symbols({name: source.path for name, source in sources.items()}, catalog)
        summary = symbols.summary
        self.assertEqual(summary["parameters"], {"profit": {"index_sets": ["option"], "source": "options.profit"}})
        self.assertEqual(summary["sets"]["client"], {"labels": 2, "source": "packages.client_id"})
        self.assertEqual({name: item["index_sets"] for name, item in summary["relations"].items()},
                         {"options": ["option", "package"], "packages": ["package", "client"]})
        # An inline restatement of a data-backed set under a plural or capitalized name is that set.
        draft = symbols.apply({
            "sets": [{"name": "Options", "elements": ["0", "1"]}],
            "variables": [{"name": "y", "index_sets": ["Options"], "domain": "binary"}],
            "objective": {"sense": "maximize", "expression": {
                "type": "sum", "index": "o", "index_set": "Options",
                "expression": {"type": "variable", "name": "y", "indices": ["o"]}}},
            "constraints": []})
        self.assertEqual([item["name"] for item in draft["sets"]], ["option"])
        self.assertEqual(draft["variables"][0]["index_sets"], ["option"])
        self.assertEqual(draft["objective"]["expression"]["index_set"], "option")


class DataSymbolsTest(unittest.TestCase):
    def test_declares_keys_values_relations_and_scalars_without_row_values(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, symbols = assignment_symbols(Path(temp))
        summary = symbols.summary
        self.assertEqual(summary["sets"], {"task": {"labels": 2, "source": "tasks.task_id"},
                                           "agent": {"labels": 2, "source": "agents.agent_id"}})
        self.assertEqual(summary["parameters"], {
            "demand": {"index_sets": ["task"], "source": "tasks.demand"},
            "capacity": {"index_sets": ["agent"], "source": "agents.capacity"},
            "cost": {"index_sets": ["task", "agent"], "source": "cost.cost"},
            "resource": {"index_sets": ["task", "agent"], "source": "resource.resource"},
            "budget": {"index_sets": [], "source": "settings.budget"},
            "penalty": {"index_sets": [], "source": "settings.penalty"},
            # Key-value inputs were already sent to the model by value.
            "max_cost": {"index_sets": [], "value": 37.0},
        })
        # A complete coefficient table needs no relation; a key-only table is one.
        self.assertEqual(summary["relations"], {"eligible": {
            "index_sets": ["task", "agent"], "listed_combinations": 2, "possible_combinations": 4,
            "source": "eligible"}})
        rendered = json.dumps({key: value for key, value in summary.items() if key != "note"})
        for value in ('"T1"', '"A"', "4.0", "10"):
            self.assertNotIn(value, rendered)

    def test_compact_draft_referencing_symbols_compiles_and_solves(self):
        draft = {
            "name": "assignment", "problem_type": "MILP", "sets": [], "parameters": [], "relations": [],
            "data_sources": [],
            "variables": [{"name": "x", "index_sets": ["task", "agent"], "domain": "binary"}],
            "objective": {"sense": "minimize", "expression": "sum(cost[t,a] * x[t,a] for t in task for a in agent)"},
            "constraints": [
                {"name": "assign", "index_sets": ["task"], "indices": ["t"],
                 "expression": "sum(x[t,a] for a in agent) == 1"},
                # The label collides with the data-backed capacity parameter.
                {"name": "capacity", "index_sets": ["agent"], "indices": ["a"],
                 "expression": "sum(resource[t,a] * x[t,a] for t in task) <= capacity[a]"},
            ],
        }
        with tempfile.TemporaryDirectory() as temp:
            sources, catalog, symbols = assignment_symbols(Path(temp))
            prompts = []
            problem, model = generate_formulation(
                "Assign each task to one agent at minimum cost within capacity.",
                data_sources=sources, catalog=catalog, data_symbols=symbols,
                request=lambda prompt: prompts.append(prompt) or json.dumps(draft),
                review_request=lambda prompt, system_prompt=None: ACCEPT,
            )
            self.assertEqual(solve_model(model)["objective"], 3.0)
        self.assertIn('"data_symbols"', prompts[0])
        self.assertEqual({item.name for item in problem.parameters}, {"cost", "resource", "capacity"})
        self.assertEqual({item.name for item in problem.data_sources}, {"cost", "resource", "agents", "tasks"})
        self.assertEqual([item.name for item in problem.constraints], ["assign", "capacity_2"])

    def test_misbound_model_declarations_are_replaced_and_reindexed(self):
        def ref(kind, name, *indices):
            return {"type": kind, "name": name, "indices": list(indices)}

        def total(index_set, index, expression):
            return {"type": "sum", "index_set": index_set, "index": index, "expression": expression}

        def times(left, right):
            return {"type": "binary", "operator": "*", "left": left, "right": right}

        draft = {
            "name": "assignment", "problem_type": "MILP",
            # The model binds its own sets, omits key columns, and orders axes agent-first.
            "sets": [{"name": "Agents", "data_source": "agents", "data_column": "agent_id"},
                     {"name": "Tasks", "elements": ["T1"], "data_source": "tasks", "data_column": "task_id"}],
            "parameters": [{"name": "c", "index_sets": ["Agents", "Tasks"], "data_source": "cost",
                            "data_columns": ["cost"]}],
            "data_sources": [{"name": "cost", "path": "cost.csv", "format": "csv"}],
            "variables": [{"name": "x", "index_sets": ["Tasks", "Agents"], "domain": "binary"}],
            "objective": {"sense": "minimize", "expression": total("Tasks", "t", total(
                "Agents", "a", times(ref("parameter", "c", "a", "t"), ref("variable", "x", "t", "a"))))},
            "constraints": [{"name": "assign", "index_sets": ["Tasks"], "indices": ["t"], "expression": {
                "type": "comparison", "operator": "=",
                "left": total("Agents", "a", ref("variable", "x", "t", "a")),
                "right": {"type": "constant", "value": 1}}}],
        }
        with tempfile.TemporaryDirectory() as temp:
            sources, catalog, symbols = assignment_symbols(Path(temp))
            problem, model = generate_formulation(
                "Assign each task to one agent at minimum cost.", data_sources=sources, catalog=catalog,
                data_symbols=symbols, request=lambda _: json.dumps(draft),
            )
            self.assertEqual(solve_model(model)["objective"], 3.0)
        self.assertEqual([item.name for item in problem.sets], ["agent", "task"])
        self.assertEqual(problem.parameters[0].data_columns, ["task_id", "agent_id", "cost"])

    def test_sparse_relation_filter_and_planner_clarification_does_not_stop_the_draft(self):
        draft = {
            "name": "eligible", "problem_type": "MILP", "sets": [], "parameters": [], "relations": [],
            "data_sources": [],
            "variables": [{"name": "x", "index_sets": ["task", "agent"], "domain": "binary"}],
            "objective": {"sense": "minimize", "expression": "sum(cost[t,a] * x[t,a] for t in task for a in agent)"},
            "constraints": [{"name": "assign", "index_sets": ["task"], "indices": ["t"],
                             "expression": "sum(x[t,a] for a in agent if (t,a) in eligible) == 1"}],
        }
        with tempfile.TemporaryDirectory() as temp, patch("src.parser._request_ollama") as request:
            paths = write_assignment_tables(Path(temp))
            replies = {
                MODELING_PLAN_PROMPT: json.dumps({"clarification": "Which agents may serve each task?"}),
                WIDE_TABLE_PROMPT: json.dumps({"unpivot": [], "unchanged": ["cost"]}),
                SYSTEM_PROMPT: json.dumps(draft),
            }
            # Compact algebra is accepted in review mode; the reviewer accepts.
            request.side_effect = lambda prompt, **kwargs: replies.get(kwargs.get("system_prompt", SYSTEM_PROMPT),
                                                                       ACCEPT)
            problem, model = generate_with_model(
                "Assign each task to an eligible agent at minimum cost.",
                paths={name: paths[name] for name in ("tasks", "agents", "cost", "eligible")},
                prepared_dir=Path(temp) / "prepared", review_formulation=True,
            )
            self.assertEqual(solve_model(model)["objective"], 3.0)
        self.assertEqual([item.name for item in problem.relations], ["eligible"])


if __name__ == "__main__":
    unittest.main()
