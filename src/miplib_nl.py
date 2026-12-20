"""Run end-to-end NL2Opt evaluation on a local MIPLIB-NL dataset."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

from pyomo import environ as pyo

from .__main__ import portable_formulation
from .formulation_review import FormulationReviewError
from .objective_review import ObjectiveReviewError
from .parser import ClarificationRequired, OLLAMA_REQUEST_TIMEOUT, generate_with_model, select_model
from .scalar_tables import benchmark_scalar_sources
from .solver import solve_model


REL_TOL = 1e-4
ABS_TOL = 1e-6
DEFAULT_SPLIT_FILE = Path(__file__).resolve().parents[1] / "benchmarks" / "miplib_nl_split.json"


def instance_inputs(directory, instance):
    """Prepare only public task inputs; never pass reference objectives or solutions."""
    description = instance["abstract_problem"]
    paths = {}
    data_descriptions = {}
    for name, entry in instance.get("files", {}).items():
        path = (directory / entry["path"]).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"Data path escapes the instance directory: {entry['path']}")
        if not path.is_file():
            raise ValueError(f"Missing benchmark data file: {entry['path']}")
        paths[name] = path
        data_descriptions[name] = {
            "published_path": entry["path"],
            "description": entry.get("description", ""),
        }
    context = json.dumps(
        {"instance_parameters": instance.get("parameters", {}), "published_files": data_descriptions},
        ensure_ascii=False,
    )
    return description, paths, context


def relaxed_model(model):
    """A copy with integrality dropped: binaries become [0, 1], integers reals."""
    relaxed = model.clone()
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(relaxed)
    return relaxed


def compare_result(reference, solution):
    status = solution["status"]
    if isinstance(reference, str) and reference.strip().casefold() in {"infeasible", "unbounded"}:
        expected = reference.strip().casefold()
        if status == expected:
            return "status_match", None
        if status in {"infeasible", "unbounded", "optimal"}:
            return "status_mismatch", None
        return "solver_inconclusive", None

    try:
        target = float(reference)
    except (ValueError, TypeError):
        return "no_reference", None
    if not math.isfinite(target):
        return "no_reference", None
    actual = solution["objective"]
    error = abs(actual - target) if actual is not None else None
    if status == "infeasible" or status == "unbounded":
        return "status_mismatch", error
    if status != "optimal" or actual is None:
        return "solver_inconclusive", error
    match = math.isclose(actual, target, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return ("objective_match" if match else "objective_mismatch"), error


def evaluate(path, *, model_name, time_limit, request_timeout, output_dir,
             review_objective=False, review_formulation=False):
    started = monotonic()
    record = {"instance": path.parent.name}
    stage = "input"
    try:
        instance = json.loads(path.read_text(encoding="utf-8-sig"))
        record["reference"] = instance.get("optimal_value")
        description, paths, context = instance_inputs(path.parent, instance)
        key_value_paths = benchmark_scalar_sources(paths, instance.get("parameters", {}))
        paths = {name: source for name, source in paths.items() if name not in key_value_paths}

        stage = "formulation"
        problem, model = generate_with_model(
            description, paths=paths, context=context,
            model_name=model_name, request_timeout=request_timeout,
            prepared_dir=output_dir / ".nl2opt-data",
            key_value_paths=key_value_paths,
            review_objective=review_objective,
            review_formulation=review_formulation,
            on_discrepancies=lambda findings: record.update(review_findings=findings),
            on_unresolved=lambda message: record.update(review_warning=message),
        )
        record["formulation_seconds"] = round(monotonic() - started, 3)
        record["formulation"] = portable_formulation(problem, output_dir)
        record["model_size"] = {
            "variables": sum(1 for _ in model.component_data_objects(pyo.Var, active=True)),
            "constraints": sum(1 for _ in model.component_data_objects(pyo.Constraint, active=True)),
        }

        stage = "solver"
        solver_started = monotonic()
        solution = solve_model(model, time_limit=time_limit)
        score, error = compare_result(record["reference"], solution)
        record.update(
            result=score,
            solver_status=solution["status"],
            objective=solution["objective"],
            absolute_error=error,
            solve_seconds=round(monotonic() - solver_started, 3),
        )
        if score in ("objective_mismatch", "status_mismatch", "solver_inconclusive"):
            # Some references are LP relaxations of models the text states with yes/no
            # decisions. A diagnostic only: the result above stays the score.
            relaxed = solve_model(relaxed_model(model), time_limit=time_limit)
            record["relaxed_result"], _ = compare_result(record["reference"], relaxed)
    except ClarificationRequired as error:
        record.update(result="clarification", detail=str(error))
    except ObjectiveReviewError as error:
        record.update(result="objective_review_rejected", detail=str(error))
    except FormulationReviewError as error:
        record.update(result="formulation_review_rejected", detail=str(error))
        if error.unreviewed is not None:
            # Still a rejection; also record what the draft the reviewer
            # rejected would have scored, to measure the gate's false alarms.
            try:
                solution = solve_model(error.unreviewed[1], time_limit=time_limit)
                score, _ = compare_result(record["reference"], solution)
                record.update(unreviewed_result=score, unreviewed_objective=solution["objective"])
            except Exception as solve_error:
                record["unreviewed_result"] = f"solver_error: {solve_error}"
    except Exception as error:
        result = f"{stage}_error"
        if stage == "formulation" and isinstance(error, RuntimeError):
            result = "provider_error"
        record.update(result=result, detail=str(error))

    record["elapsed_seconds"] = round(monotonic() - started, 3)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the upstream dataset directory.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--instances", nargs="+", help="Benchmark folder names to evaluate.")
    selection.add_argument("--all", action="store_true", help="Evaluate every available instance.")
    selection.add_argument("--split", choices=("dev", "test"),
                           help="Evaluate a named split from --split-file (tune on dev; run test at milestones).")
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE,
                        help="JSON file with dev and test instance lists (default: %(default)s).")
    parser.add_argument("--model", help="Local Ollama model tag; overrides OLLAMA_MODEL.")
    review = parser.add_mutually_exclusive_group()
    review.add_argument("--review-objective", action="store_true", help="Check and, if needed, repair the objective.")
    review.add_argument("--review-formulation", action="store_true", help="Diagnose and review the full formulation.")
    parser.add_argument("--time-limit", type=float, default=60, help="HiGHS seconds per instance (default 60).")
    parser.add_argument(
        "--request-timeout", type=float, default=OLLAMA_REQUEST_TIMEOUT,
        help=f"Ollama seconds per request (default: {OLLAMA_REQUEST_TIMEOUT}).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Path for the incremental JSON report.")
    parser.add_argument("--dataset-revision", help="Record the upstream revision used for this run.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("--time-limit must be positive and finite")
    if not math.isfinite(args.request_timeout) or args.request_timeout < 0.001:
        parser.error("--request-timeout must be at least 0.001 seconds and finite")

    model_name = select_model(args.model)
    dataset = args.dataset.resolve()
    available = {path.parent.name: path for path in sorted(dataset.glob("*/instance.json"))}
    if not available:
        parser.error(f"No instance.json files found under {dataset}")
    if args.split:
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        selected = list(dict.fromkeys(split[args.split]))
        args.dataset_revision = args.dataset_revision or split.get("revision")
    else:
        selected = list(available) if args.all else list(dict.fromkeys(args.instances))
    missing = set(selected) - available.keys()
    if missing:
        parser.error(f"Instances not found: {', '.join(sorted(missing))}")

    output = args.output.resolve()
    if output.is_relative_to(dataset):
        parser.error("Write the report outside the benchmark dataset.")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "benchmark": "MIPLIB-NL",
        "dataset_revision": args.dataset_revision,
        "provider": "ollama",
        "model": model_name,
        "review_objective": args.review_objective,
        "review_formulation": args.review_formulation,
        "split": args.split,
        "time_limit_seconds": args.time_limit,
        "request_timeout_seconds": args.request_timeout,
        "relative_tolerance": REL_TOL,
        "absolute_tolerance": ABS_TOL,
        "selected": selected,
        "results": [],
    }
    counts = Counter()
    for name in selected:
        print(f"{name}: running", file=sys.stderr, flush=True)
        record = evaluate(
            available[name], model_name=model_name, time_limit=args.time_limit,
            request_timeout=args.request_timeout, output_dir=output.parent,
            review_objective=args.review_objective,
            review_formulation=args.review_formulation,
        )
        report["results"].append(record)
        counts[record["result"]] += 1
        report["counts"] = dict(counts)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(f"{name}: {record['result']} (objective={record.get('objective')}, "
              f"reference={record.get('reference')})", flush=True)
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
