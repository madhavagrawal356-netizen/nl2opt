# How NL2Opt works

NL2Opt asks a language model to write a formulation, then checks and solves it with ordinary code. The model only writes algebra. Data values come from your tables, the compiler checks every reference, and HiGHS does the solving. The same schema and compiler handle every domain; flight crew scheduling and transportation are test cases, not special cases.

## Pipeline

```mermaid
flowchart TD
    A[Problem text or file] --> B[Prepare model inputs]
    C[Optional CSV or JSON tables] --> B
    D[Optional context file or RAG documents] --> B
    B --> E[Modeling plan]
    E --> F[Schema-guided formulation draft]
    F --> G[Normalize and validate typed JSON]
    G --> H[Compile to Pyomo]
    C -->|Rows read locally| H
    G -->|Schema error feedback| F
    H -->|Compiler error feedback| F
    H --> I{Review enabled?}
    I -->|Accepted or disabled| J[Return formulation]
    I -->|Revision requested| F
    I -->|Unresolved findings, as a warning| J
    I -->|Deterministic check fails| L[Stop before solve]
    F -->|Clarification or no valid draft| L
    J -->|Solve requested| K[HiGHS solution and status]
```

| Stage | What happens |
| --- | --- |
| Inputs | The [CLI](../src/__main__.py) and the [web app](../streamlit_app.py) accept problem text, tables, and context separately. Ordinary tables contribute their names and columns to the prompts; the compiler reads their rows. [Scalar tables](../src/scalar_tables.py) (`--key-value`) instead supply named numeric values directly to the prompts. [Wide-table preparation](../src/wide_tables.py) can unpivot a coefficient matrix into key columns plus one value column without changing the original file. |
| Optional retrieval | [LangChain and Chroma retrieval](../src/retrieval.py) splits TXT, Markdown, or PDF documents, embeds them locally through Ollama, and retrieves up to four passages from an in-memory index. Excerpts carry their source filename and PDF page and join any `--context` text before planning, drafting, and review. Tables are never embedded. |
| Data symbols | [Data-symbol inference](../src/data_symbols.py) reads each table locally and declares a set per key column, a parameter per numeric value column, a relation for sparse key combinations, and scalar parameters from key-value files and single-row tables. A table keyed by a unique first text column treats its other text columns as descriptions. Absent entries of a data-backed parameter are 0, as in GAMS. A column that names another table's rows becomes a relation: in `options(option_id, package_id, profit)`, `profit` is per option and `(option, package)` is a relation. The model receives these names, index sets and label counts, not the values, and writes only variables, the objective, and constraints. Its response schema has no file-binding fields, extra parameters must be single stated constants, and extra sets hold at most 20 inline labels, so a draft cannot enumerate or invent table values. |
| Plan and draft | The [parser](../src/parser.py) first asks for a plan: sets, parameters, decisions, objective, and constraint scopes. The draft request includes that plan, the original request, and the schema, which is passed to the model host as the response format, so decoding cannot produce unknown fields or invalid values. Hosted APIs that reject schemas fall back to plain JSON mode. Only a first draft may answer with a clarification; retries must return a formulation. Drafts are capped at 2,048 tokens for compact algebra and 4,096 for expression trees, doubled for Qwen 3.5 models and hosted APIs. `--generator-model` uses a separate model for drafts only. |
| Validation and compilation | The [Pydantic schema](../src/schema.py) defines the saved JSON format. A [restricted algebra parser](../src/compact_expressions.py) lowers compact expressions to that schema without executing code. The [compiler](../src/compiler.py) validates references, index scopes, data bindings, and linearity, then builds a Pyomo model. Building one model stops after 10 million steps. See [index rules](#index-rules) below. |
| Repair and review | With `--review-formulation`, a diagnostic turns schema and compiler errors into instructions for the next draft. [Reference repair](../src/reference_repair.py) can patch an index binding or a sparse relation filter. When an error points at one expression, [expression repair](../src/expression_repair.py) rewrites only that expression and its scope (up to two rewrites per expression and four per draft) before falling back to a full new draft. After compilation, the [semantic reviewer](../src/formulation_review.py) compares readable math with the request and can ask for changes or a clarification. See [Review](#review) below. |
| Output and solve | The result is the typed formulation, optionally saved as JSON. With `--solve`, the [solver wrapper](../src/solver.py) runs HiGHS through `highspy`, or through the HiGHS build in SciPy when `highspy` cannot load (for example when Windows Smart App Control blocks it), and returns a termination status, the objective, and variable values when a solution exists. The `solve` command skips the language model entirely. |

## Compact algebra

Drafts are written in compact algebra, for example `sum(cost[i,j] * x[i,j] for i in jobs for j in staff)`, and translated into the JSON expression schema without executing code. Saved formulations and CLI output use the JSON schema.

The parser accepts a few unambiguous spellings that models produce:

- a single `=` for equality, and chained bounds (`2 <= x <= 5` becomes two constraints);
- comma-separated loops (`for i in A, j in B` or `sum(body, i in A)`), and a trailing `for i in A` as the constraint's scope;
- a filter that selects one member (`if v == 'boat'`), and filters that compare indices or data, decided before solving (`if j != i`, `if t > 1`, `if target[e] == n`, `if t >= start[z]`); a trailing `if` limits a constraint's rows the same way;
- declared names with spaces (renamed to identifiers), chained subscripts (`y[c][r]`), and declared names copied with brackets (`x[i,j]`);
- loops over a declared relation (`for (i,j) in R`, `for i, j in R`, or `for j in R[i]`), which become sums filtered by that relation, whichever order the relation lists its sets in;
- a loop without a set (`for chassis`), which takes the set from the declaration it indexes.

A label that reads as a number compares as that number, and ordering a text label is an error. An unknown name is reported with the closest declared names. Filters on decision variables and `min`, `max`, or `abs` are rejected with the linear rewrite: a filter becomes a coefficient, and an extremum becomes an auxiliary variable with one bound per term. Retries stay in compact algebra, with the syntax error as feedback.

## Index rules

- An index may name a member of a set with inline elements (`x['boat']`) or a numeric member of any set (`x[1]`), checked against the loaded data. A bound alias takes precedence.
- A reference that omits its indices takes the one member its constraint names on each missing set (`fleet[1] = balance` reads `balance[1]`).
- Constraint indices that cannot change a row (unused, rebound by an inner sum, or named after a member of their set) are dropped, since they only repeat identical rows. When a constraint declares one unused index and its expression uses one unbound name, that name is taken as the alias.
- Over an ordered inline set, `x[t-1]` refers to the previous member; a lag before the first member is 0, as in GAMS.
- An index may be a lookup, `y[package[o]]` or `y[o.package]`: the member that the parameter `package` names for `o`, read from the data before solving. A looked-up value outside the set is an error, and a decision variable cannot be a lookup.
- The compiler rejects sums over an empty inline set and sum terms with a variable that ignores the sum's alias.

## Review

`--review-formulation` (on by default in the web app) adds a semantic review after the formulation compiles.

- Each variable carries a short description of the decision it represents, so the reviewer can check coefficients for terse names such as `x` and `y`.
- For text-only problems, numbers stated in the request that no term uses are listed for the reviewer, each with its excerpt; a dropped coefficient usually leaves its number unused.
- The reviewer can cross-check explicit objective weights against quoted wording from the request.
- Numeric matrix headers that exactly match a companion table's index labels are recognized.
- A finding the reviewer copies verbatim onto a changed draft is ignored, and a repeated finding ends the revision rounds.
- Reviewer, diagnosis, and rewrite replies are decoded against their own JSON schemas with capped string lengths, so a reply stays parseable even when the model starts reasoning in prose.

There are three draft attempts in total and up to two reference patches. Findings that remain are a model's judgment, not proof, so the last compiled draft is solved and the findings are reported as a warning (on stderr in the CLI, next to the solution in the web app, and as `review_warning` in benchmark reports). The same applies when the reviewer returns no usable verdict. Two deterministic checks still stop the run: a constraint that forces every variable in it to zero (typically a share written as `total <= 0.4 * total`), and stated objective weights that the objective lacks.

`--review-objective` is a lighter alternative that checks only the objective. It can replace the objective once, then recompiles and rechecks it; a rejection stops the run.

## Wide tables

For a wide matrix, describe which headers are index values (for example, agent IDs). The model proposes a mapping, and Python validates it and reshapes a copy of the table. A saved formulation may reference generated CSV files in a `.nl2opt-data` folder beside it; keep those files with the formulation when you move it.
