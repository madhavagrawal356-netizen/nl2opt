# NL2Opt

NL2Opt is a local engine for turning a natural-language problem, optional datasets, and optional reference documents into a reviewable linear or mixed-integer formulation and, on request, a solution. It uses the same schema and compiler for all domains; flight crew scheduling is a test case, not a requirement. No cloud API key or model training is required. The pipeline runs end to end, but benchmark results show that formulation accuracy is not yet reliable.

## Architecture

```mermaid
flowchart TD
    A[Problem text or file] --> B[Prepare model inputs]
    C[Optional CSV or JSON datasets] --> B
    D[Optional context file or RAG documents] --> B
    B --> E[Local Ollama modeling plan]
    E --> F[Schema-guided formulation draft]
    F --> G[Normalize and validate typed JSON]
    G --> H[Compile to Pyomo]
    C -->|Read rows locally| H
    G -->|Schema error feedback| F
    H -->|Compiler error feedback| F
    H --> I{Semantic review enabled?}
    I -->|Accepted or disabled| J[Return formulation]
    I -->|Whole-formulation revision requested| F
    F -->|Clarification or no valid draft| L[Stop before solve]
    I -->|Unresolved findings| L
    J -->|Solve requested| K[HiGHS solution and status]
```

| Stage | Implementation and data flow |
| --- | --- |
| User inputs | The [CLI](./src/__main__.py) accepts problem text, local datasets, and context independently. Ordinary `--data` tables contribute logical names and columns to the prompts; the compiler reads their rows. [Scalar tables](./src/scalar_tables.py) passed with `--key-value` instead supply named numeric values directly to the prompts. [Wide-table preparation](./src/wide_tables.py) can unpivot coefficient matrices into key columns plus one value column without changing the originals. |
| Optional retrieval | [LangChain and Chroma retrieval](./src/retrieval.py) splits TXT/MD/PDF documents, embeds them locally through Ollama, and retrieves up to four passages from an in-memory index. Excerpts carry their source filename and PDF page when applicable and join any supplied `--context` before table preparation, planning, drafting, and review. Datasets are not embedded. |
| Data symbols | [Data-symbol inference](./src/data_symbols.py) reads each table locally and declares a set per key column (identifier-like names, text columns, or the smallest unique leading columns), a parameter per numeric value column, a relation for sparse key combinations, a table keyed by a unique first text column (`labor_rates(task_code, task_description, rate)`) treats the other text columns as descriptions, absent entries of a data-backed parameter are 0 (as in GAMS), a relation linking each row to the rows it references (in `options(option_id, package_id, profit)`, `option_id` names the table, so `profit` is per option and `(option, package)` is a relation), and scalar parameters from key-value files and single-row tables. The model receives their names, index sets, provenance and label counts (not values), and only writes variables, the objective, and constraints. Its response schema then has no file-binding or relation fields: extra parameters must be single stated constants, and extra sets hold at most 20 inline labels, so a draft cannot enumerate or invent table values. If a draft still binds a file itself, the matching generated declaration replaces it, references are renamed and reindexed, and unused declarations are dropped. |
| Plan and draft | The [Ollama parser](./src/parser.py) first proposes sets, parameters, decisions, objective, and constraint scopes. The generator receives that advisory plan, the original request, and the schema. Draft requests pass that schema (or its compact-algebra variant) to Ollama as the response format, so decoding cannot produce unknown fields, untagged expressions, missing indices, or invalid enum values. Only a first draft may answer with a clarification; retries must return a formulation. Draft output is capped (2,048 tokens for compact algebra, 4,096 for expression trees). If planning asks for a clarification, drafting continues without a plan. `--model` selects the default for all roles; `--generator-model` overrides only the draft and its retries. |
| Deterministic validation | The [Pydantic schema](./src/schema.py) defines the saved JSON contract. In whole-formulation review mode, a [restricted algebra parser](./src/compact_expressions.py) can lower compact expressions to that same typed JSON without executing code. The [compiler](./src/compiler.py) validates references, index scopes, data bindings, and linearity, then builds a Pyomo model. An index may name a member of a set with inline elements (`x['boat']`), or a numeric member of any set (`x[1]`), checked against the loaded data; a bound alias takes precedence. A reference that omits its indices takes the one member its constraint names on each missing set (`fleet[1] = balance` reads `balance[1]`). Constraint indices that cannot change a row (unused, rebound by an inner sum, or named after a member of their set) are dropped, since they only repeat identical rows. When a constraint declares one unused index and its expression uses one unbound name, that name is taken as the alias. Over an ordered inline set, `x[t-1]` refers to the previous member; a lag before the first member is 0, as in GAMS. An index may also be a lookup, `y[package[o]]`: the member that the parameter `package` names for `o`, read from the data before solving. A looked-up value outside the set is an error, and a decision variable cannot be a lookup. The compiler rejects sums over an empty inline set and sum terms with a variable that ignores the sum's alias (counted once per member). |
| Repair and review | With `--review-formulation`, an Ollama diagnostic can turn schema/compiler errors into instructions for the generator. [Targeted reference repair](./src/reference_repair.py) can patch eligible index bindings or sparse relation filters and recompile. When an error points at one expression (the objective or a single constraint), [local expression repair](./src/expression_repair.py) asks the model to rewrite only that expression and its scope, with the rest of the draft as context, and may add a scalar the request states. It allows up to two rewrites per expression and four per draft before falling back to a full regenerated draft, because regenerating everything to fix one constraint often breaks another. After compilation, the [semantic reviewer](./src/formulation_review.py) compares readable math with the source and can request changes or clarification. Each variable carries a short description of the decision it represents, so the reviewer can check coefficient associations for terse names such as `x` and `y`. It can also check certain explicit scalar objective weights. For text-only problems, numbers stated in the request that no term uses are listed for the reviewer and, on a retry, for the generator, each with its excerpt; a dropped coefficient usually leaves its number unused. A constraint that forces two or more nonnegative variables to zero (typically a share written as `total <= 0.4 * total`) is a deterministic finding. A finding the reviewer copies verbatim onto a changed draft is ignored. Reviewer, diagnosis and rewrite replies are decoded against their own JSON schemas with capped string lengths, so a model that starts reasoning in prose still returns a parseable reply. There are three draft attempts total and up to two targeted reference patches; unresolved findings stop the run. The older [objective-only reviewer](./src/objective_review.py) is an alternative, not an additional gate. |
| Output and solve | The CLI can return or save the typed formulation. With `--solve`, the [HiGHS solver wrapper](./src/solver.py) (through `highspy`, or through the HiGHS build in SciPy when `highspy` cannot load, for example when Windows Smart App Control blocks it) also returns a termination status, objective and variable values when available. The standalone `solve` command skips the language model and retrieval entirely. |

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

Install and start [Ollama](https://ollama.com/download), then download a local model once. The default is [Qwen3 8B](https://ollama.com/library/qwen3:8b) (about 5 GB; it fits an 8 GB GPU at the default 8K context), which was more accurate than Qwen 2.5 Coder 7B on held-out NL4Opt problems (see below). Qwen3 answers directly by default; add `--think` to let it reason first, which is roughly ten times slower. Once downloaded, inference runs locally at `127.0.0.1:11434`; no API key or `.env` is needed.

```powershell
ollama pull qwen3:8b
.\.venv-nl2opt\Scripts\python.exe -m src formulate --text "Maximize 3x + 2y subject to x + y <= 4, with x and y nonnegative integers." --output formulation.json
.\.venv-nl2opt\Scripts\python.exe -m src solve formulation.json
```

- To choose another installed local model, use `--model TAG` or set the `OLLAMA_MODEL` environment variable. For problems with data files, [Qwen 3.5 35B-A3B](https://ollama.com/library/qwen3.5) (`ollama pull qwen3.5:35b-a3b`, about 22 GB) is markedly better: on MIPLIB-NL dev it reached the solver on 20 of 40 instances, against 9 to 12 for Qwen3 8B (see below). It is a mixture-of-experts model with about 3B active parameters. On an 8 GB GPU with 32 GB of RAM it splits between GPU and RAM; a MIPLIB-NL dev run took 101 minutes, against 57 for Qwen3 8B. NL2Opt gives Qwen 3.5 models a 16K context and twice the draft token budget. Adjust `--request-timeout` if needed on CPU.
- To use an experimental generator without changing the planner or reviewer, use `--generator-model TAG`. Pair it with `--review-formulation` for adapters trained on compact algebra.
- Use `--file problem.txt` or `--file -` instead of `--text` for longer or piped descriptions.
- Use `--data NAME=PATH` for each CSV or JSON table and refer to those names in your problem. The model receives a catalog of file labels and columns, not the table rows. The compiler reads the tables locally.
- Use `--key-value NAME=PATH` for a headerless CSV of numeric scalar inputs (one `key,value` pair per line). The local model receives the named values, including the first row, and can use needed scalars inline.
- Add `--review-objective` to `formulate` or the benchmark runner for an extra local model review before solving. It can replace the objective once, without changing any other part of the formulation, then recompiles and rechecks it. A rejection stops the run; an approval is a model judgment, not proof that the formulation matches the request.
- Whole-formulation review accepts compact algebra from the local model (for example, `sum(cost[i,j] * x[i,j] for i in jobs for j in staff)`). It translates that notation into the original JSON expression schema without executing code. It also accepts a few unambiguous spellings that local models produce: a single `=` for equality, comma-separated loops (`for i in A, j in B` or `sum(body, i in A)`), a trailing `for i in A` as the constraint's scope, chained bounds (`2 <= x <= 5` becomes two constraints), a filter that selects one member (`if v == 'boat'`), declared names with spaces (renamed to identifiers), chained subscripts (`y[c][r]`), and loops over a declared relation (`for (i,j) in R`, `for i, j in R`, or `for j in R[i]`), which become sums filtered by that relation. Relation indices are placed by their sets, so `for (package, option) in options` and `if package in packages[client]` work whichever order the relation lists. Several filters joined by `and` go on the nested sums that bind their aliases. A filter may also compare indices or data, which is decided before solving: `if j != i`, `if t > 1`, `if target[e] == n` or `if t >= start[z]`; a trailing `if` limits a constraint's rows the same way (`x[t] >= 2 for t in T if t > 1`). A label that reads as a number compares as that number, and ordering a text label is an error. A loop without a set (`for chassis)`) takes it from the declaration it indexes. An unknown name gets the closest declared names, and a set alias used as a number is reported as a label. Filters on decision variables and `min`/`max`/`abs` are rejected with the linear rewrite (a filter becomes a coefficient; an extremum becomes an auxiliary variable with one bound per term). Retries stay in compact algebra, with the syntax error as feedback. Declared names copied with brackets (`x[i,j]`) are reduced to the symbol. CLI output and saved formulations still use the original schema. Before solving, review sees a readable algebra rendering and can cross-check explicit scalar objective weights against quoted wording from the request.
- Add `--review-formulation` to enable whole-formulation review instead of objective-only review. It recognizes numeric matrix headers that exactly match a companion CSV's index labels. For compiler reference errors it can repair an index-binding subtree or ground a filter in a coefficient table's verified key columns without discarding sparse eligibility. Patches go through the same schema, compiler, and review checks. A repeated review finding ends the revision rounds instead of another retry. Findings that remain are a local model's judgment, not proof: the last compiled draft is solved and the findings are reported as a warning (on stderr, and as `review_warning` in benchmark reports). The same applies when the reviewer returns no usable verdict, or when the revisions it asked for do not compile. Only the deterministic checks still stop the run: a constraint that forces every variable in it to zero, and stated objective weights that the objective lacks. On MIPLIB-NL dev, the strict gate blocked 12 drafts, 5 of them correct; the 7 wrong ones scored zero either way.
- For a wide matrix, describe which headers represent index values (for example, agent IDs). The model proposes a mapping and Python validates it and reshapes the table, without modifying the original. A saved formulation may reference generated CSVs in `.nl2opt-data` beside it; keep those files with the formulation when moving it.
- Use `--context notes.txt` to include optional reference text verbatim, or repeat `--rag FILE` to retrieve relevant passages from local text, Markdown, or PDF documents.
- Add `--solve` to return both the generated formulation and its solution in one call. An under-specified or unsupported prompt can return a clarification instead.

## Supported models

The same schema handles scalar and indexed variables, continuous/integer/binary decisions, linear objectives and constraints, and sums over explicit or file-backed sets and sparse relations. Use constraints for variable bounds. Nonlinear expressions and strict inequalities are not supported. The compiler checks mathematical structure, but it cannot prove that an LLM preserved every requirement in the original text. Review generated formulations before relying on results.

## Solve with optional reference documents (RAG)

Install [LangChain and Chroma retrieval dependencies](./requirements-rag.txt) and pull the local embedding model once:

```powershell
.\.venv-nl2opt\Scripts\python.exe -m pip install -r requirements-rag.txt
ollama pull nomic-embed-text
```

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src formulate --file problem.txt --data parts=parts.csv --rag handbook.pdf --rag policy.md --solve
```

The problem can come from `--text` or `--file`. Omit `--data` if the problem supplies its own data; omit `--rag` to skip retrieval and its dependencies. Use a text-layer PDF or an extracted text file for scanned documents. LangChain splits the supplied documents, local Ollama embeds them, and an in-memory Chroma collection retrieves up to four passages for that request. It passes excerpts with source filenames and PDF page numbers into planning, formulation, and any enabled review. CSV/JSON datasets still go through the compiler, not the vector store. The existing on-disk Chroma database is neither queried nor changed.

## Web app

[streamlit_app.py](./streamlit_app.py) is a web front end. Users describe a problem, optionally upload CSV or JSON tables, and get the algebra, the solution, and a downloadable formulation. The Evals page shows the recorded benchmark results and runs the built-in eval set with the chosen model.

```powershell
.\.venv-nl2opt\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-nl2opt\Scripts\python.exe -m streamlit run streamlit_app.py
```

Two kinds of model are available in the sidebar:

- **Hosted API, with the user's own key**: any OpenAI-compatible chat API. OpenRouter, Together AI and Groq are presets, and any other base URL works. The user enters the host's model id and their key. The key stays in that browser session on the server and goes only to the chosen host. It is not stored, logged, or shown in errors. Requests ask for the same JSON schemas as with Ollama, and fall back to plain JSON mode on hosts that reject schemas.
- **Local Ollama**: listed when an Ollama server runs on the same machine. It never appears on a cloud host.

Once a key is entered, the app reads the host's model list and offers a dropdown, filtered to Qwen models by default. It preselects `qwen/qwen3.5-35b-a3b` when the host lists it. This lets visitors use the same open-weight Qwen models as the local benchmarks without running them. In OpenRouter's catalog on 2026-12-29, that model cost $0.14 per million input tokens and $1.00 per million output tokens, so one formulate-and-solve run costs well under a cent. Other open Qwen models are listed too, such as `qwen/qwen3.5-9b`, `qwen/qwen3-14b`, `qwen/qwen3-32b` and `qwen/qwen3-30b-a3b`. Some Qwen models on these hosts, such as the `plus`, `flash` and `max` variants, are proprietary API models rather than open weights. Hosted runs have not been benchmarked; the scores below come from local Ollama.

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, then this repository, branch `main`, and main file `streamlit_app.py`. Under advanced settings, choose Python 3.12.
3. No secrets are needed, because each user brings their own key. Do not put a shared key in the app's secrets unless you mean to pay for every visitor.

Streamlit Cloud installs [requirements.txt](./requirements.txt) on Linux, where `highspy` loads normally. [.streamlit/config.toml](./.streamlit/config.toml) caps uploads at 5 MB, hides tracebacks from users, and turns off usage statistics.

### Guardrails

[src/guardrails.py](./src/guardrails.py) and [src/providers.py](./src/providers.py) apply these limits. Each limit is an environment variable, so a private deployment can raise it.

| Guardrail | Default | Variable |
| --- | --- | --- |
| Problem text length | 12,000 characters | `NL2OPT_MAX_DESCRIPTION_CHARS` |
| Uploads | 8 files, CSV or JSON only, 5 MB and 1,000,000 cells each, parsed before use | `NL2OPT_MAX_FILES`, `NL2OPT_MAX_FILE_MB`, `NL2OPT_MAX_TABLE_CELLS` |
| Model size passed to the solver | 200,000 variables and 200,000 constraints | `NL2OPT_MAX_VARIABLES`, `NL2OPT_MAX_CONSTRAINTS` |
| Solver time limit | 30 seconds | `NL2OPT_MAX_TIME_LIMIT` |
| Pace per browser session | 10 seconds between runs, 30 runs per hour | `NL2OPT_MIN_SECONDS_BETWEEN_RUNS`, `NL2OPT_MAX_RUNS_PER_HOUR` |
| Concurrent runs per server | 2 | `NL2OPT_CONCURRENT_RUNS` |
| Tokens per model reply | 8,192 (drafts and reviews have smaller caps) | - |
| Endpoints | HTTPS only; hosts that resolve to private, loopback or link-local addresses are refused, so the server cannot be used to reach its own network | `NL2OPT_ALLOW_LOCAL_ENDPOINTS=1` allows a model on localhost or a LAN |

The model never sees table rows. Its algebra is parsed with `ast` and never executed, and building one model stops after 10 million steps. Findings that review cannot resolve are shown as warnings next to the solution, while the deterministic checks still stop a run.

### Evals

[src/evals.py](./src/evals.py) holds eight short problems with known answers. They cover an LP, a binary selection, a diet, an integer case whose LP relaxation differs (400 against 375), a soft target, an infeasible request, and transportation and assignment problems read from [benchmarks/evals](./benchmarks/evals). [tests/test_evals.py](./tests/test_evals.py) checks every expected answer against an independent Pyomo model. Run the set from the Evals page or from the command line:

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src.evals --model qwen3:8b
$env:NL2OPT_API_KEY = "..."; .\.venv-nl2opt\Scripts\python.exe -m src.evals --base-url https://openrouter.ai/api/v1 --model MODEL_ID
```

The key comes from `NL2OPT_API_KEY` rather than a command-line flag, so it stays out of shell history. The GitHub Actions workflow [tests.yml](./.github/workflows/tests.yml) runs the unit suite on every push. It mocks all model calls, so it needs no key. The MIPLIB-NL and NL4Opt runners below remain the larger benchmarks.

### Use your own fine-tuned model

Choose it as the **drafting model**. Planning and review keep the main model.

- **Locally**: install the pilot from the fine-tuning section below with `ollama create nl2opt-qwen:pilot -f .benchmarks/tuning/Modelfile`, then pick it under *Drafting model*, or pass `--generator-model nl2opt-qwen:pilot` on the command line.
- **In the cloud**: serve the merged weights behind an OpenAI-compatible endpoint, for example a host that runs custom models or a vLLM server. Then enter that base URL, and the model's id as *Drafting model id*.

The current pilot did not beat its stock base in the held-out test, and that base, Qwen 2.5 Coder 7B, scores below Qwen3 8B. A tuned model worth deploying needs a newer base and a larger corpus.

## Evaluate on MIPLIB-NL

Point the runner at the [MIPLIB-NL dataset](https://github.com/optsuite/MIPLIB-NL/tree/main/dataset) from a local checkout or a downloaded subset. The runner uses the selected model to formulate each problem and HiGHS to solve it. The model receives the problem description, instance parameters, published data descriptions, and column names, but not the reference objective, reference formulation, or solver script.

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src.miplib_nl .benchmarks/miplib-nl/dataset --instances air03 assign1-5-8 enlight4 markshare_4_0 p0201 flugpl --time-limit 60 --output .benchmarks/miplib-nl-rerun.json
```

Use `--all` instead of `--instances` to run every instance in your local dataset. Use `--model` to choose the model and `--request-timeout` to adjust its request deadline separately from the HiGHS time limit. The JSON report is updated after each case and retains the provider, model, generated formulation, model size, timings, solver status, and comparison with the published result. A numeric match requires an optimal solver status and an objective within the runner's tolerances (relative `1e-4`, absolute `1e-6`). A time-limited incumbent is reported separately, even if it matches the reference. Matching the objective or infeasibility status is not proof of formulation equivalence.

### Dev and test split

[benchmarks/miplib_nl_split.json](./benchmarks/miplib_nl_split.json) fixes 40 dev and 40 held-out test instances. Both come from the 184 upstream instances with under 1 MB of data and a usable reference, drawn with a recorded seed and upstream revision. The dev split includes the six instances used during development. Tune on `dev` and run `test` only at milestones. A sparse checkout downloads just those instances (about 14 MB):

```powershell
git clone --filter=blob:none --no-checkout https://github.com/optsuite/MIPLIB-NL.git .benchmarks/miplib-nl-full
git -C .benchmarks/miplib-nl-full sparse-checkout init --no-cone
.\.venv-nl2opt\Scripts\python.exe -c "import json; s=json.load(open('benchmarks/miplib_nl_split.json')); print('\n'.join(f'/dataset/{n}/' for n in s['dev']+s['test']))" | git -C .benchmarks/miplib-nl-full sparse-checkout set --no-cone --stdin
git -C .benchmarks/miplib-nl-full checkout 9f14ad1782eaa547f7dad982d1edb186321ffd88
.\.venv-nl2opt\Scripts\python.exe -m src.miplib_nl .benchmarks/miplib-nl-full/dataset --split dev --review-formulation --output .benchmarks/dev.json
```

For the full suite, clone the upstream repository and point the runner at its dataset:

```powershell
git clone https://github.com/optsuite/MIPLIB-NL.git .benchmarks/miplib-nl-full
.\.venv-nl2opt\Scripts\python.exe -m src.miplib_nl .benchmarks/miplib-nl-full/dataset --all --output .benchmarks/miplib-nl-full-results.json
```

Each record's `result` is the score. Two diagnostics never change it. `relaxed_result` re-solves a mismatched model with integrality dropped: some references (the `ab*` instances, for example) are LP relaxations of models whose text states yes/no decisions. `unreviewed_result` solves the last compiled draft when a deterministic review check stops the run (and, in reports from before review findings became warnings, any rejected draft).

### Recorded MIPLIB-NL results

All runs use `--review-formulation`, a 60-second solver time limit, and one run per configuration. A run takes 1 to 2 hours. "Correct" is an objective or status match with the reference.

| Run | Split | Correct | Correct incl. LP-relaxation references | Reached the solver |
| --- | --- | ---: | ---: | ---: |
| Qwen3 8B, seven development iterations | dev (40) | 1-4 | 1-4 | 9-12 |
| Qwen 3.5 35B-A3B | dev (40) | 7 (2 with the old strict review gate) | 9 | 20 |
| Qwen 3.5 35B-A3B | **test (40)** | **3** (1 with the strict gate) | 4 | 10 |

The test split is the honest estimate: **3 of 40 (7.5%)**. Fixes were tuned on dev only. Both 35B runs predate the warning policy (see `--review-formulation` above). Their warning-policy numbers count the recorded `unreviewed_result` of each draft that review rejected on judgment alone. With the strict gate, review blocked 12 dev drafts, 5 of them correct, and 6 test drafts, 2 of them correct.

What limits the score:

- **Formulation**: 16 dev and 28 test instances never produced a valid model within three attempts. The causes vary: unknown or misspelled names, index bindings that do not match a declaration, empty sets, and constructs outside the algebra (string methods, `len`, conditional expressions).
- **Reference labels**: the `ab*` references (`ab67`, `ab69`, `ab71`, `ab72`) are LP relaxations of models whose text describes yes/no decisions; the 35B formulations match them exactly once integrality is dropped (`relaxed_result`). `markshare_4_0`'s text says "meets or exceeds" where the reference needs equality. `ex1010-pi` and `neos-3610173-itata` reference data files that are missing from the dataset.
- **Time limit**: `ej` reached the reference objective but was still proving optimality at 60 seconds, so it counts as inconclusive.

The 35B model also needs memory: Ollama 0.40.24 on an 8 GB GPU crashed twice in about 150 requests with CUDA out-of-memory while copying its prompt cache. It restarts on its own, and the client now retries a request once after a server error.

Earlier results, with Qwen 2.5 Coder 7B on six development instances, matched only `air03`; that run predates the split. Local report files (Git-ignored): `.benchmarks/data-symbols/dev-qwen3-r{1..7}.json`, `dev-q35-35b-r2.json`, and `test-q35-35b-r1.json`, each with a `.log.jsonl` of model requests.

### Controlled checks and live RAG smoke test

| Check | What it established |
| --- | --- |
| Seeded index-binding error | A live Qwen repair corrected an unbound index in a controlled draft. The patched formulation passed review and solved to **11**. This was a replay, not a successful end-to-end `pk1` run. |
| Transportation objective audit | The first draft minimized an unweighted sum: its reported objective was **6**, but its shipments cost **10** at the stated rates. The audit flagged the missing weights. A revised draft independently checked out at the true optimum of **6**, but the semantic reviewer still rejected it. This was not an automatic solve success. |
| PDF retrieval plus solve | The correct passage on PDF page 2 ranked first. With that passage supplying the margin of **9** and a `--key-value` CSV supplying inventory of **4**, the live pipeline returned **4 kits** and an optimal objective of **36**. An earlier ordinary-table attempt used the wrong bound, and a reviewed attempt failed a column binding. The successful run verifies retrieval plus scalar-input solving, not general file-backed formulation accuracy. |

Local reports: `.benchmarks/reference-repair-qwen25/{index-replay,transport-audit-verified,transport-final-replay}.json` and `.benchmarks/rag-smoke/pdf-solved.json`.

The local regression suite passed **43 tests** after RAG integration. It checks engine behavior, not the model's accuracy on unseen problems. Run it without an API key:

```powershell
.\.venv-nl2opt\Scripts\python.exe -m unittest discover -s tests -v
```

## Evaluate on NL4Opt

[NL4Opt](https://arxiv.org/abs/2303.08233) problems are short, text-only LP/MILP word problems: every number is in the description, so no data files are passed. The runner expects the JSON Lines release with reference objectives from [CardinalOperations/NL4OPT](https://huggingface.co/datasets/CardinalOperations/NL4OPT) (`NL4OPT_with_optimal_solution.json`, 245 problems, cc-by-nc-4.0). Problems are numbered by line (`nl4opt-0001`, ...). The model receives only the question text.

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src.nl4opt .benchmarks/nl4opt/dataset/NL4OPT_with_optimal_solution.json --split dev --review-formulation --output .benchmarks/nl4opt/dev.json
```

[benchmarks/nl4opt_split.json](./benchmarks/nl4opt_split.json) fixes 80 dev and 165 test problems (seeded; the runner checks the file's SHA-256). Tune on `dev` and run `test` only at milestones; `--all`, `--first N` and `--instances` are also available. A match uses the MIPLIB-NL tolerances, widened to half a unit in the reference's last printed decimal. The 14 problems labelled "No Best Solution" are scored separately: an infeasible or unbounded result is a `status_match`, anything else `unlabelled_reference`. For a mismatch, the report also re-solves the same formulation with integrality flipped (`other_domains`). The labels are inconsistent about whether counts are integers, so this separates a domain disagreement from a structural error; it does not change the score.

### Recorded NL4Opt results

Qwen 2.5 Coder 7B with `--review-formulation`, one run each. Three repeats of one configuration on dev gave identical results.

| Split (problems with a numeric reference) | Baseline, Qwen 2.5 Coder | v7, Qwen 2.5 Coder | v7, Qwen3 8B | Qwen3, right up to integrality |
| --- | ---: | ---: | ---: | ---: |
| Dev (79) | 35 (44.3%) | 62 (78.5%) | 68 (86.1%) | 73 (92.4%) |
| Test (152) | 61 (40.1%) | 103 (67.8%) | **116 (76.3%)** | 123 (80.9%) |

Changes were tuned on dev only, so the test row is the honest estimate. On test, the share of drafts that reached the solver rose from 86 to 147 of 152. Most of the gain came from variable descriptions (the reviewer had rejected correct drafts because it could not tell `x` from `y`), literal inline-set members, dropping constraint indices that cannot vary a row, and the unused-number and forced-zero checks. Several remaining dev mismatches are label errors (`nl4opt-0016`, `0080`, `0175`, and `0211`, whose reference is `-99999`). Most other errors are the model's algebra: a one-item minimum applied to a total, a reversed "at most twice", or a share merged with a resource limit.

After unresolved review findings became warnings, Qwen3 8B scored **69 of 79** on dev (`qwen3-warn-dev.json`), one more than before: the problem that review used to block now matches, and one other problem swapped between right and wrong. That is ordinary run-to-run variation. The test row has not been rerun under the warning policy.

Qwen3 8B, now the default, ran the same v7 pipeline without thinking; on dev only two of its errors were neither label noise nor integrality. With `--think`, Qwen3 reasons before each answer: on one checked problem it fixed an error, but it took about 150 seconds per problem on an 8 GB laptop GPU (keep the default 8K context; a larger one spills the model onto the CPU). A prompt rule telling the model that counts are integers and divisible amounts are real lowered dev accuracy to 63 and was reverted.

`--samples N` (on `formulate` and the NL4Opt runner) samples N formulations, solves each, and keeps the majority solver outcome ([consensus](./src/consensus.py)). The first sample is the usual greedy draft; later samples vary only planning and drafting (temperature 0.7, fixed seeds), and sampling stops once one outcome holds a majority. The NL4Opt runner's `--escalate-think` lets one thinking draft decide when no outcome holds a majority. On dev, three Qwen3 samples with escalation reached **69 of 79 (87.3%)**, one more than a single draft, at twice the time: the first two samples agreed on 70 of 80 problems, so sampling adds little diversity, and the single escalation was also wrong. It is an option, not the default.

Local reports (Git-ignored): `.benchmarks/nl4opt/{baseline-r1,v7-dev-r1,v7-test-r1,qwen3-nothink-dev,qwen3-nothink-test,qwen3-domains-dev,qwen3-vote-dev,qwen3-warn-dev}.json`, each with a `.log.jsonl` of model requests where available.

## Generator fine-tuning pilot

The synthetic corpus builder checks each authored draft with the normal compiler and solver and compares its optimum with an independent calculation. It trains on production, selection, assignment, and transportation. Parity and soft targets are held out by family; no MIPLIB-NL inputs are used. This pilot uses inline data, so it does not establish performance on file-backed benchmark instances.

```powershell
.\.venv-nl2opt\Scripts\python.exe -m src.tuning_data --output .benchmarks/tuning/data
.\.venv-tuning\Scripts\python.exe -m src.tune_generator --base .benchmarks/tuning/qwen-base --train .benchmarks/tuning/data/train.jsonl --output .benchmarks/tuning/adapter
.\.venv-nl2opt\Scripts\python.exe -m src.tuning_eval --heldout .benchmarks/tuning/data/heldout.jsonl --models qwen2.5-coder:7b nl2opt-qwen:pilot --output .benchmarks/tuning/comparison.json
```

The trainer expects a local Hugging Face checkpoint and a separate CUDA environment with PyTorch, Transformers, PEFT, Accelerate, and bitsandbytes. It saves only the adapter and tokenizer, not a second copy of the base weights. For the local pilot, the adapter was merged into the original weights with PEFT and exported as Q4_K_M GGUF using llama.cpp. The exported weights and the stock chat template are referenced by the local pilot Modelfile; install them with `ollama create nl2opt-qwen:pilot -f .benchmarks/tuning/Modelfile`.

The evaluator expects both model tags to have already been installed locally in Ollama. It reports first-draft compilation and objective agreement separately; objective agreement is not proof of mathematical equivalence.

### Pilot results

The corpus contained **96 training examples** and **24 held-out examples**. The local QLoRA run used 24 optimizer steps with gradient accumulation of two (48 examples used). Mean assistant training loss fell from **0.330** over the first four steps to **0.160** over the last four. That improvement did not carry over to the four held-out cases tested through Ollama.

The comparison used the same four first-draft prompts (two parity and two soft-target cases), with no planning, review, or repair. It was not a MIPLIB-NL run or a full evaluation of the held-out split.

| Ollama generator | Compiled | Objective matches | Observed failure |
| --- | ---: | ---: | --- |
| Stock `qwen2.5-coder:7b` | 0/4 | 0/4 | Schema or compiler failures; no timeouts. |
| Tuned `nl2opt-qwen:pilot` | 0/4 | 0/4 | Schema or compiler failures; no timeouts. |
| `deepseek-r1:7b` | 0/4 | 0/4 | Three 180-second request timeouts and one schema error from a wrapped JSON response. |

Stock Qwen remains the default: neither the pilot adapter nor the DeepSeek challenger demonstrated an improvement in this test. Local reports: `.benchmarks/tuning/adapter/training.json`, `.benchmarks/tuning/comparison.json`, and `.benchmarks/tuning/deepseek-challenger.json`.
