# NL2Opt

Turn a plain-language problem into a reviewable linear or mixed-integer optimization formulation. A local model drafts the formulation, Pydantic validates the JSON, the compiler checks references and linearity, and HiGHS solves the resulting Pyomo model. No cloud API key or model training is required.

## Setup

From the project root, create a new environment and install the dependencies:

```powershell
python -m venv .venv-nl2opt
.\.venv-nl2opt\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `./.venv-nl2opt/bin/python` in place of the Windows executable above and below.

## Solve an existing formulation locally

No API key is needed. Data paths in a saved formulation are relative to the JSON file.

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src solve data/transportation.json
.\.venv-nl2opt\Scripts\python.exe -m src solve data/crew_scheduling.json
```

The expected optimal costs are 3,400 and 340,160, respectively. The crew example tests sparse relations and binary decisions; it is not a special case in the compiler. Solver output is JSON with a termination status, objective value (when a primal solution exists), and indexed variable values.

## Formulate from natural language with Ollama

Install and start [Ollama](https://ollama.com/download), then download a local model once. The default is [Qwen 2.5 Coder 7B](https://ollama.com/library/qwen2.5-coder:7b). Once downloaded, inference runs locally at `127.0.0.1:11434`; no API key or `.env` is needed.

```powershell
ollama pull qwen2.5-coder:7b
.\.venv-nl2opt\Scripts\python.exe -m src formulate --text "Maximize 3x + 2y subject to x + y <= 4, with x and y nonnegative integers." --output formulation.json
.\.venv-nl2opt\Scripts\python.exe -m src solve formulation.json
```

- To choose another installed local model, use `--model deepseek-r1:7b` or set the `OLLAMA_MODEL` environment variable. Start with a 7B model; larger variants require more memory and can generate more slowly. Adjust `--request-timeout` if needed on CPU.
- Use `--file problem.txt` or `--file -` instead of `--text` for longer or piped descriptions.
- Use `--data NAME=PATH` for each CSV or JSON table and refer to those names in your problem. The model receives a catalog of file labels and columns, not the table rows. The compiler reads the tables locally.
- Use `--key-value NAME=PATH` for a headerless CSV of numeric scalar inputs (one `key,value` pair per line). The local model receives the named values, including the first row, and can use needed scalars inline. It drafts the objective, variables, and constraint scopes before producing the formulation JSON.
- Add `--review-objective` to `formulate` or the benchmark runner for an extra local model review before solving. It can replace the objective once, without changing any other part of the formulation, then recompiles and rechecks it. A rejection stops the run; an approval is a model judgment, not proof that the formulation matches the request.
- Alternatively, add `--review-formulation` to diagnose schema or compiler errors before a retry and check the whole formulation against the original problem before solving. The same local Ollama model uses separate diagnosis, generation, and review prompts. Within the usual three draft attempts, a semantic finding can trigger one revision of the full formulation; it must pass validation, compilation, and review again. The CLI reports discrepancies on stderr, and the benchmark report records them. Unresolved findings stop the run before solving. Use one review flag at a time.
- For a wide matrix, describe which headers represent index values (for example, agent IDs). The model proposes a mapping and Python validates it and reshapes the table, without modifying the original. A saved formulation may reference generated CSVs in `.nl2opt-data` beside it; keep those files with the formulation when moving it.
- Use `--context notes.txt` to include optional reference text in the local prompt.
- Add `--solve` to return both the generated formulation and its solution in one call. An under-specified or unsupported prompt can return a clarification instead.

## Supported models

The same schema handles scalar and indexed variables, continuous/integer/binary decisions, linear objectives and constraints, and sums over explicit or file-backed sets and sparse relations. Use constraints for variable bounds. Nonlinear expressions and strict inequalities are not supported. The compiler checks mathematical structure, but it cannot prove that an LLM preserved every requirement in the original text. Review generated formulations before relying on results.

## Evaluate on MIPLIB-NL

Point the runner at the [MIPLIB-NL dataset](https://github.com/optsuite/MIPLIB-NL/tree/main/dataset) from a local checkout or a downloaded subset. The runner uses the selected model to formulate each problem and HiGHS to solve it. The model receives the problem description, instance parameters, published data descriptions, and column names, but not the reference objective, reference formulation, or solver script.

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src.miplib_nl .benchmarks/miplib-nl/dataset --instances air03 assign1-5-8 enlight4 markshare_4_0 p0201 flugpl --time-limit 60 --output .benchmarks/miplib-nl-rerun.json
```

Use `--all` instead of `--instances` to run every instance in your local dataset. Use `--model` to choose the model and `--request-timeout` to adjust its request deadline separately from the HiGHS time limit. The JSON report is updated after each case and retains the provider, model, generated formulation, model size, timings, solver status, and comparison with the published result. A numeric match requires an optimal solver status and an objective within the runner's tolerances (relative `1e-4`, absolute `1e-6`). A time-limited incumbent is reported separately, even if it matches the reference. Matching the objective or infeasibility status is not proof of formulation equivalence.

For the full suite, clone the upstream repository and point the runner at its dataset:

```powershell
git clone https://github.com/optsuite/MIPLIB-NL.git .benchmarks/miplib-nl-full
.\.venv-nl2opt\Scripts\python.exe -m src.miplib_nl .benchmarks/miplib-nl-full/dataset --all --output .benchmarks/miplib-nl-full-results.json
```

Run the regression tests without an API key:

```powershell
.\.venv-nl2opt\Scripts\python.exe -m unittest discover -s tests -v
```
