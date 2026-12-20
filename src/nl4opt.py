"""Run end-to-end NL2Opt evaluation on NL4Opt word problems with reference objectives.

Expects the JSON Lines release with optimal values (one {"en_question", "en_answer"}
object per line), e.g. NL4OPT_with_optimal_solution.json from CardinalOperations/NL4OPT.
Problems are text only: every number is in the description, so no data files are passed.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

from pyomo import environ as pyo

from .__main__ import portable_formulation
from .compiler import PyomoCompiler
from .consensus import formulate_by_vote
from .formulation_review import FormulationReviewError
from .miplib_nl import ABS_TOL, REL_TOL
from .objective_review import ObjectiveReviewError
from .parser import ClarificationRequired, OLLAMA_REQUEST_TIMEOUT, generate_with_model, select_model
from .solver import solve_model

NO_SOLUTION_LABEL = "no best solution"
DEFAULT_SPLIT_FILE = Path(__file__).resolve().parents[1] / "benchmarks" / "nl4opt_split.json"


def load_problems(path):
    """Number problems by their line order: nl4opt-0001, nl4opt-0002, ..."""
    problems = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            problems[f"nl4opt-{len(problems) + 1:04d}"] = (row["en_question"], str(row["en_answer"]).strip())
    return problems


def compare_objective(reference, solution):
    """Score against a published value, allowing for the precision it was printed with."""
    status, actual = solution["status"], solution["objective"]
    if reference.casefold() == NO_SOLUTION_LABEL:
        # The label does not say whether the problem is infeasible, unbounded or mislabelled.
        return ("status_match" if status in {"infeasible", "unbounded"} else "unlabelled_reference"), None
    target = float(reference)
    error = abs(actual - target) if actual is not None else None
    if status in {"infeasible", "unbounded"}:
        return "status_mismatch", error
    if status != "optimal" or actual is None:
        return "solver_inconclusive", error
    decimals = len(reference.partition(".")[2]) if "." in reference and "e" not in reference.casefold() else 0
    printed_tolerance = 0.5 * 10 ** -decimals if decimals else 0
    match = math.isclose(actual, target, rel_tol=REL_TOL, abs_tol=max(ABS_TOL, printed_tolerance))
    return ("objective_match" if match else "objective_mismatch"), error


_RELAXED = {"integer": "real", "nonnegative_integer": "nonnegative_real", "binary": "binary"}
_ROUNDED = {"real": "integer", "nonnegative_real": "nonnegative_integer"}


def _other_domains(problem, reference, time_limit):
    """Diagnostic only: re-solve with integrality flipped to separate label ambiguity from model errors.

    The labels are inconsistent about whether counts are integers, so a mismatch that
    disappears under the other choice is a domain disagreement, not a structural error.
    Binary variables are kept, so a formulation with only binaries is not re-solved.
    """
    integer = any(item.domain in _RELAXED and item.domain != "binary" for item in problem.variables)
    mapping = _RELAXED if integer else _ROUNDED
    variables = [item.model_copy(update={"domain": mapping.get(item.domain, item.domain)})
                 for item in problem.variables]
    if all(old.domain == new.domain for old, new in zip(problem.variables, variables)):
        return None
    flipped = problem.model_copy(update={"variables": variables, "problem_type": "MILP"})
    try:
        solution = solve_model(PyomoCompiler(flipped).compile(), time_limit=time_limit)
    except Exception as error:  # noqa: BLE001 - a diagnostic must not change the scored result
        return {"change": "relaxed" if integer else "integer", "error": str(error)}
    return {"change": "relaxed" if integer else "integer", "objective": solution["objective"],
            "result": compare_objective(reference, solution)[0]}


def evaluate(name, question, reference, *, model_name, request_timeout, time_limit, output_dir,
             review_objective=False, review_formulation=False, samples=1, think=None, escalate_think=False):
    started = monotonic()
    record = {"instance": name, "reference": reference}
    stage = "formulation"
    try:
        def generate(*, temperature, seed, reasoning=think):
            return generate_with_model(
                question, paths={}, model_name=model_name, request_timeout=request_timeout,
                prepared_dir=output_dir / ".nl2opt-data",
                review_objective=review_objective, review_formulation=review_formulation,
                on_discrepancies=lambda findings: record.update(review_findings=findings),
                on_unresolved=lambda message: record.update(review_warning=message),
                think=reasoning, temperature=temperature, seed=seed,
            )

        if samples > 1:
            escalate = (lambda: generate(temperature=0, seed=None, reasoning=True)) if escalate_think else None
            problem, model, solution, votes = formulate_by_vote(generate, samples=samples, time_limit=time_limit,
                                                                escalate=escalate)
            record["votes"] = votes
        else:
            problem, model = generate(temperature=0, seed=None)
            solution = None
        record["formulation_seconds"] = round(monotonic() - started, 3)
        record["formulation"] = portable_formulation(problem, output_dir)
        record["model_size"] = {
            "variables": sum(1 for _ in model.component_data_objects(pyo.Var, active=True)),
            "constraints": sum(1 for _ in model.component_data_objects(pyo.Constraint, active=True)),
        }
        stage = "solver"
        if solution is None:
            solution = solve_model(model, time_limit=time_limit)
        score, error = compare_objective(reference, solution)
        record.update(result=score, solver_status=solution["status"], objective=solution["objective"],
                      absolute_error=error)
        if score in {"objective_mismatch", "status_mismatch"}:
            record["other_domains"] = _other_domains(problem, reference, time_limit)
    except ClarificationRequired as error:
        record.update(result="clarification", detail=str(error))
    except ObjectiveReviewError as error:
        record.update(result="objective_review_rejected", detail=str(error))
    except FormulationReviewError as error:
        record.update(result="formulation_review_rejected", detail=str(error))
    except Exception as error:
        result = "provider_error" if stage == "formulation" and isinstance(error, RuntimeError) else f"{stage}_error"
        record.update(result=result, detail=str(error))
    record["elapsed_seconds"] = round(monotonic() - started, 3)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="NL4Opt JSON Lines file with en_question and en_answer.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--instances", nargs="+", help="Problem ids such as nl4opt-0001.")
    selection.add_argument("--all", action="store_true", help="Evaluate every problem.")
    selection.add_argument("--first", type=int, help="Evaluate the first N problems.")
    selection.add_argument("--split", choices=("dev", "test"),
                           help="Evaluate a named split from --split-file (tune on dev; run test at milestones).")
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE,
                        help="JSON file with dev and test problem ids (default: %(default)s).")
    parser.add_argument("--model", help="Local Ollama model tag; overrides OLLAMA_MODEL.")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--review-objective", action="store_true", help="Check and, if needed, repair the objective.")
    review.add_argument("--review-formulation", action="store_true", help="Diagnose and review the full formulation.")
    parser.add_argument("--time-limit", type=float, default=60, help="HiGHS seconds per problem (default 60).")
    parser.add_argument("--request-timeout", type=float, default=OLLAMA_REQUEST_TIMEOUT,
                        help=f"Ollama seconds per request (default: {OLLAMA_REQUEST_TIMEOUT}).")
    parser.add_argument("--output", type=Path, required=True, help="Path for the incremental JSON report.")
    parser.add_argument("--samples", type=int, default=1,
                        help="Sample this many formulations and keep the majority solved outcome (default 1).")
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--think", dest="think", action="store_true", default=None,
                          help="Let a reasoning model (such as qwen3) think before answering.")
    thinking.add_argument("--no-think", dest="think", action="store_false",
                          help="Ask a reasoning model to answer directly.")
    parser.add_argument("--escalate-think", action="store_true",
                        help="With --samples, if no outcome holds a majority, let one thinking draft decide.")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.escalate_think and args.samples < 2:
        parser.error("--escalate-think needs --samples 2 or more")
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be positive and finite")

    model_name = select_model(args.model)
    dataset = args.dataset.resolve()
    problems = load_problems(dataset)
    if args.split:
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
        if split.get("sha256") not in (None, digest):
            parser.error("The dataset file differs from the one the split was made for (sha256 mismatch).")
        selected = list(dict.fromkeys(split[args.split]))
    elif args.all:
        selected = list(problems)
    elif args.first is not None:
        selected = list(problems)[:max(args.first, 0)]
    else:
        selected = list(dict.fromkeys(args.instances))
    missing = set(selected) - problems.keys()
    if missing:
        parser.error(f"Problems not found: {', '.join(sorted(missing))}")

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "benchmark": "NL4Opt", "dataset_file": dataset.name, "provider": "ollama", "model": model_name,
        "review_objective": args.review_objective, "review_formulation": args.review_formulation,
        "time_limit_seconds": args.time_limit, "request_timeout_seconds": args.request_timeout,
        "relative_tolerance": REL_TOL, "absolute_tolerance": ABS_TOL,
        "samples": args.samples, "think": args.think, "escalate_think": args.escalate_think,
        "split": args.split, "selected": selected, "results": [],
    }
    counts = Counter()
    for name in selected:
        question, reference = problems[name]
        print(f"{name}: running", file=sys.stderr, flush=True)
        record = evaluate(name, question, reference, model_name=model_name, request_timeout=args.request_timeout,
                          time_limit=args.time_limit, output_dir=output.parent,
                          review_objective=args.review_objective, review_formulation=args.review_formulation,
                          samples=args.samples, think=args.think, escalate_think=args.escalate_think)
        report["results"].append(record)
        counts[record["result"]] += 1
        report["counts"] = dict(counts)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(f"{name}: {record['result']} (objective={record.get('objective')}, reference={reference})", flush=True)
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
