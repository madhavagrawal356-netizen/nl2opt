"""A small authored eval set with known answers, runnable against any provider.

The cases cover continuous and integer decisions, data files, a soft target,
an infeasible request, and a case where integrality changes the optimum. Each
expected value is checked by tests/test_evals.py with an independent model.
The set is small on purpose: a run costs a few cents on a hosted API.

usage:
    python -m src.evals --model qwen3:8b                         # local Ollama
    NL2OPT_API_KEY=... python -m src.evals --base-url https://openrouter.ai/api/v1 --model MODEL_ID

The key is read from NL2OPT_API_KEY, not from the command line, so it stays out
of shell history.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic

from .miplib_nl import compare_result
from .parser import ClarificationRequired, generate_with_model
from .solver import solve_model

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "evals"

EVAL_CASES = [
    {
        "id": "production-lp",
        "description": (
            "A glass company makes batches of doors and windows. Each batch of doors earns 3 thousand dollars "
            "and each batch of windows earns 5 thousand dollars. Plant 1 has 4 hours per week, and each batch "
            "of doors uses 1 hour there. Plant 2 has 12 hours per week, and each batch of windows uses 2 hours "
            "there. Plant 3 has 18 hours per week; each batch of doors uses 3 hours and each batch of windows "
            "uses 2 hours there. Batches may be fractional. Maximize weekly profit in thousands of dollars."
        ),
        "expected": 36,
    },
    {
        "id": "project-selection",
        "description": (
            "Choose which of three projects to fund with a budget of 5 million dollars. Project A costs 2 "
            "million and returns 5 million, project B costs 3 million and returns 4 million, and project C "
            "costs 1 million and returns 3 million. Each project is either fully funded or not funded. "
            "Maximize the total return in millions of dollars."
        ),
        "expected": 9,
    },
    {
        "id": "diet",
        "description": (
            "A meal plan uses oats and beans. A serving of oats costs 0.50 dollars and provides 4 grams of "
            "protein and 2 grams of fiber. A serving of beans costs 0.80 dollars and provides 7 grams of "
            "protein and 6 grams of fiber. The plan needs at least 28 grams of protein and at least 18 grams "
            "of fiber. Servings may be fractional. Minimize the cost in dollars."
        ),
        "expected": 3.2,
    },
    {
        "id": "staffing-integer",
        "description": (
            "A help desk hires full-time staff at 100 dollars per day, each covering 8 hours, and part-time "
            "staff at 55 dollars per day, each covering 4 hours. It needs at least 30 hours of coverage per "
            "day and at least one full-time employee. Staff counts are whole numbers. Minimize the daily cost."
        ),
        "expected": 400,
    },
    {
        "id": "soft-target",
        "description": (
            "Let integer coverage x be between 0 and 3. Target coverage is 5, but allow falling short and "
            "minimize the nonnegative shortfall."
        ),
        "expected": 2,
    },
    {
        "id": "infeasible-oven",
        "description": (
            "A bakery must bake at least 50 loaves today, but its oven holds at most 40 loaves per day. "
            "Each loaf costs 1 dollar to bake. Minimize the baking cost."
        ),
        "expected": "infeasible",
    },
    {
        "id": "transport-csv",
        "description": (
            "Ship goods from plants to markets at minimum total cost. The plants table gives each plant's "
            "supply, the markets table gives each market's demand, and the shipping_costs table gives the "
            "cost per unit shipped from each plant to each market. Each plant ships at most its supply, and "
            "each market receives at least its demand. Shipments may be fractional."
        ),
        "tables": {"plants": "plants.csv", "markets": "markets.csv", "shipping_costs": "shipping_costs.csv"},
        "expected": 125,
    },
    {
        "id": "assignment-csv",
        "description": (
            "Assign each worker to exactly one task and each task to exactly one worker. The "
            "assignment_costs table gives the cost of each worker doing each task. Minimize the total cost."
        ),
        "tables": {"assignment_costs": "assignment_costs.csv"},
        "expected": 9,
    },
]

MATCH = {"objective_match", "status_match"}


def run_case(case, *, model_name, endpoint=None, generator_model_name=None, time_limit=30,
             request_timeout=None, review_formulation=True):
    """Formulate and solve one case; return a record with its score."""
    started = monotonic()
    record = {"id": case["id"], "expected": case["expected"]}
    paths = {name: DATA_DIR / file for name, file in case.get("tables", {}).items()}
    try:
        with tempfile.TemporaryDirectory() as temp:
            problem, model = generate_with_model(
                case["description"], paths=paths, model_name=model_name, endpoint=endpoint,
                generator_model_name=generator_model_name, request_timeout=request_timeout,
                prepared_dir=Path(temp) / ".nl2opt-data", review_formulation=review_formulation,
                on_unresolved=lambda message: record.update(review_warning=message),
            )
            solution = solve_model(model, time_limit=time_limit)
        record["result"], _ = compare_result(case["expected"], solution)
        record.update(status=solution["status"], objective=solution["objective"])
    except ClarificationRequired as error:
        record.update(result="clarification", detail=str(error))
    except Exception as error:  # noqa: BLE001 - every failure is a scored outcome
        record.update(result="error", detail=f"{type(error).__name__}: {error}")
    record["seconds"] = round(monotonic() - started, 1)
    return record


def run_evals(*, cases=None, on_record=None, **settings):
    records = []
    for case in cases or EVAL_CASES:
        record = run_case(case, **settings)
        records.append(record)
        if on_record is not None:
            on_record(record)
    return {"passed": sum(record["result"] in MATCH for record in records), "total": len(records),
            "records": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Ollama tag, or the hosted model id with --base-url.")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL; the key comes from NL2OPT_API_KEY.")
    parser.add_argument("--generator-model", help="A separate drafting model (for example a fine-tuned one).")
    parser.add_argument("--cases", nargs="+", help="Case ids to run (default: all).")
    parser.add_argument("--time-limit", type=float, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    endpoint = None
    if args.base_url:
        from .providers import HostedEndpoint

        endpoint = HostedEndpoint(args.base_url, os.getenv("NL2OPT_API_KEY", ""))
    cases = [case for case in EVAL_CASES if not args.cases or case["id"] in args.cases]
    report = run_evals(cases=cases, model_name=args.model, endpoint=endpoint,
                       generator_model_name=args.generator_model, time_limit=args.time_limit,
                       on_record=lambda record: print(f"{record['id']}: {record['result']}", file=sys.stderr))
    print(f"Passed {report['passed']} of {report['total']}", file=sys.stderr)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
