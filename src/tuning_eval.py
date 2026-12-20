"""Compare first drafts on the family-held-out fine-tuning pilot cases."""

import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path
from time import monotonic

from .compact_expressions import expand_compact_expressions
from .compiler import PyomoCompiler
from .parser import _request_ollama
from .schema import OptimizationProblem
from .solver import solve_model
from .tune_generator import read_records


def evaluate(heldout, models, output, per_family, timeout):
    counts = Counter()
    cases = []
    for case in read_records(heldout):
        family = case["family"]
        if counts[family] < per_family:
            cases.append(case)
            counts[family] += 1
    if not cases:
        raise ValueError("No held-out cases to evaluate.")

    report = {"scope": "first draft only; objective match is not a proof of equivalence",
              "models": models, "cases": [case["id"] for case in cases], "results": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    for model_name in models:
        for case in cases:
            started = monotonic()
            record = {"model": model_name, "case": case["id"], "family": case["family"],
                      "reference": case["reference"], "compiled": False}
            system, user, _ = case["messages"]
            try:
                raw = _request_ollama(user["content"], system_prompt=system["content"],
                                      model_name=model_name, timeout=timeout)
            except RuntimeError as error:
                record.update(result="provider_error", detail=str(error))
            else:
                try:
                    draft = json.loads(raw)
                    if isinstance(draft, dict) and set(draft) == {"clarification"}:
                        record.update(result="clarification", detail=draft["clarification"])
                    else:
                        problem = OptimizationProblem.model_validate(expand_compact_expressions(draft))
                        # This corpus is inline. Do not open paths invented by the model.
                        if problem.data_sources:
                            raise ValueError("The held-out input supplied no external tables.")
                        compiled = PyomoCompiler(problem).compile()
                        record.update(compiled=True, formulation=problem.model_dump(mode="json"))
                        answer = solve_model(compiled, time_limit=5)
                        match = answer["status"] == "optimal" and isclose(
                            answer["objective"], case["reference"], rel_tol=1e-6, abs_tol=1e-6,
                        )
                        record.update(result="objective_match" if match else "solver_mismatch",
                                      status=answer["status"], objective=answer["objective"])
                except (ValueError, RuntimeError, ArithmeticError) as error:
                    record.update(result="draft_error", detail=str(error))
            record["seconds"] = round(monotonic() - started, 2)
            report["results"].append(record)
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            temp.replace(output)
            print(f"{model_name} {case['id']}: {record['result']} ({record['seconds']}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    if args.per_family < 1:
        parser.error("--per-family must be positive")
    evaluate(args.heldout, args.models, args.output, args.per_family, args.timeout)
