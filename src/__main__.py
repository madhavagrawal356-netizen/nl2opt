import argparse
import json
import math
import os
import sys
from pathlib import Path

from .compiler import PyomoCompiler
from .schema import OptimizationProblem
from .solver import solve_model


def parse_data_flags(flags):
    paths = {}
    for entry in flags:
        name, separator, path = entry.partition("=")
        if not separator or not name.isidentifier() or not path or name in paths:
            raise ValueError(f"Expected a unique data source as NAME=PATH; got {entry!r}.")
        paths[name] = Path(path)
    return paths


def portable_formulation(problem, base_dir):
    document = problem.model_dump(mode="json", exclude_none=True)
    for entry in document["data_sources"]:
        try:
            entry["path"] = Path(os.path.relpath(entry["path"], base_dir)).as_posix()
        except ValueError:
            # Windows cannot make a relative path between different drives.
            entry["path"] = Path(entry["path"]).as_posix()
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src", description="Formulate and solve LPs and MILPs.")
    commands = parser.add_subparsers(dest="command", required=True)

    solve = commands.add_parser("solve", help="Solve a saved formulation locally.")
    solve.add_argument("formulation", type=Path)
    solve.add_argument("--time-limit", type=float, metavar="SECONDS")

    formulate = commands.add_parser("formulate", help="Translate natural language with local Ollama.")
    description = formulate.add_mutually_exclusive_group(required=True)
    description.add_argument("--text", help="Problem description.")
    description.add_argument("--file", help="UTF-8 problem description file, or - for stdin.")
    formulate.add_argument("--data", action="append", default=[], metavar="NAME=PATH")
    formulate.add_argument(
        "--key-value", action="append", default=[], metavar="NAME=PATH",
        help="Headerless CSV of scalar key,value pairs.",
    )
    formulate.add_argument("--context", type=Path, help="Optional UTF-8 reference text.")
    formulate.add_argument("--rag", type=Path, action="append", default=[], metavar="DOCUMENT",
                           help="Retrieve relevant passages from a local .txt, .md, or .pdf file; repeat for multiple files.")
    formulate.add_argument("--model", help="Local Ollama model tag; overrides OLLAMA_MODEL.")
    formulate.add_argument("--generator-model", help="Optional local tag for drafts only; leaves planning and review unchanged.")
    formulate.add_argument("--request-timeout", type=float, metavar="SECONDS", help="Model request timeout.")
    formulate.add_argument("--output", type=Path, help="Save the formulation JSON.")
    formulate.add_argument("--solve", action="store_true", help="Also solve the generated formulation.")
    review = formulate.add_mutually_exclusive_group()
    review.add_argument("--review-objective", action="store_true", help="Check and, if needed, repair the objective.")
    review.add_argument("--review-formulation", action="store_true", help="Diagnose and review the full formulation.")
    formulate.add_argument("--time-limit", type=float, metavar="SECONDS", help="Solver time limit with --solve.")
    formulate.add_argument("--samples", type=int, default=1, metavar="N",
                           help="Sample N formulations, solve each, and keep the majority outcome.")
    thinking = formulate.add_mutually_exclusive_group()
    thinking.add_argument("--think", dest="think", action="store_true", default=None,
                          help="Let a reasoning model (such as qwen3) think before answering.")
    thinking.add_argument("--no-think", dest="think", action="store_false",
                          help="Ask a reasoning model to answer directly.")

    args = parser.parse_args(argv)
    try:
        if args.command == "solve":
            path = args.formulation.resolve()
            problem = OptimizationProblem.model_validate_json(path.read_text(encoding="utf-8-sig"))
            model = PyomoCompiler(problem, base_dir=path.parent).compile()
            response = solve_model(model, time_limit=args.time_limit)
        else:
            from .parser import ClarificationRequired, generate_with_model

            if args.request_timeout is not None and (
                not math.isfinite(args.request_timeout) or args.request_timeout < 0.001
            ):
                raise ValueError("--request-timeout must be at least 0.001 seconds and finite.")
            if args.time_limit is not None and not args.solve:
                raise ValueError("--time-limit requires --solve when formulating a problem.")
            paths = parse_data_flags(args.data)
            key_value_paths = parse_data_flags(args.key_value)
            if args.text is not None:
                description_text = args.text
            elif args.file == "-":
                description_text = sys.stdin.read()
            else:
                description_text = Path(args.file).read_text(encoding="utf-8-sig")
            context = args.context.read_text(encoding="utf-8-sig") if args.context else ""
            base_dir = args.output.resolve().parent if args.output else Path.cwd()
            if args.samples < 1:
                raise ValueError("--samples must be at least 1.")

            def generate(*, temperature=0, seed=None):
                return generate_with_model(
                    description_text,
                    paths=paths,
                    context=context,
                    rag_paths=args.rag,
                    model_name=args.model,
                    generator_model_name=args.generator_model,
                    request_timeout=args.request_timeout,
                    prepared_dir=base_dir / ".nl2opt-data",
                    key_value_paths=key_value_paths,
                    review_objective=args.review_objective,
                    review_formulation=args.review_formulation,
                    on_discrepancies=lambda findings: print(
                        "Formulation review requested a revision: " + json.dumps(findings), file=sys.stderr,
                    ),
                    on_unresolved=lambda message: print(
                        "Warning: solving the last compiled draft despite review findings. " + message,
                        file=sys.stderr,
                    ),
                    think=args.think, temperature=temperature, seed=seed,
                )

            try:
                if args.samples > 1:
                    from .consensus import formulate_by_vote

                    problem, model, _, votes = formulate_by_vote(generate, samples=args.samples,
                                                                 time_limit=args.time_limit)
                    print("Sample outcomes: " + json.dumps(votes), file=sys.stderr)
                else:
                    problem, model = generate()
            except ClarificationRequired as error:
                print(json.dumps({"clarification": str(error)}, indent=2))
                return 2

            response = portable_formulation(problem, base_dir)
            if args.output:
                args.output.write_text(json.dumps(response, indent=2) + "\n", encoding="utf-8")
            if args.solve:
                # Stdout remains relative to the caller, even when --output is elsewhere.
                response = {
                    "formulation": portable_formulation(problem, Path.cwd()),
                    "solution": solve_model(model, time_limit=args.time_limit),
                }
        print(json.dumps(response, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, ArithmeticError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
