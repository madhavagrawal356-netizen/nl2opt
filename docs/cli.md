# Command-line guide

The command line runs everything on your machine: a local model through [Ollama](https://ollama.com), and the compiler and solver in Python. No API key is needed.

## Install

NL2Opt is tested on Python 3.12 and 3.13. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Solve a saved formulation

`solve` needs no language model. Data paths in a saved formulation are relative to the JSON file.

```bash
python -m src solve data/transportation.json     # optimal cost 3,400
python -m src solve data/crew_scheduling.json    # optimal cost 340,160
```

The output is JSON with the termination status, the objective value (when a solution exists), and the value of each indexed variable. The crew example uses sparse relations and binary decisions.

## Formulate from plain language

Install and start [Ollama](https://ollama.com/download), then download a model once:

```bash
ollama pull qwen3:8b
python -m src formulate --text "Maximize 3x + 2y subject to x + y <= 4, with x and y nonnegative integers." --review-formulation --solve
```

Without `--solve`, `formulate` prints the formulation; `--output formulation.json` saves it for `solve` later. If the request is under-specified, the model can answer with a clarifying question instead.

| Option | What it does |
| --- | --- |
| `--text TEXT`, `--file FILE` | The problem description; `--file -` reads standard input. |
| `--data NAME=PATH` | A CSV or JSON table, referred to as `NAME` in the problem. Repeat for each table. The model sees the name and columns, not the rows. |
| `--key-value NAME=PATH` | A headerless CSV of numeric `key,value` pairs. The model sees these values and can use them inline. |
| `--context FILE` | Reference text included verbatim. |
| `--rag FILE` | Retrieve relevant passages from a TXT, Markdown, or PDF document; repeat for several (see [below](#reference-documents)). |
| `--review-formulation` | Review the whole formulation against the request before solving (recommended; see [Review](./how-it-works.md#review)). |
| `--review-objective` | A lighter review of the objective only. |
| `--solve`, `--time-limit SECONDS` | Solve the formulation with HiGHS, optionally with a time limit. |
| `--model TAG` | The Ollama model for every step; the `OLLAMA_MODEL` environment variable sets the default. |
| `--generator-model TAG` | A different model for drafts only, such as a fine-tuned one; planning and review keep `--model`. |
| `--request-timeout SECONDS` | The deadline for each model request; raise it on a CPU. |
| `--think`, `--no-think` | Let a reasoning model such as Qwen3 think before answering (roughly ten times slower), or ask it to answer directly (the default). |
| `--samples N` | Draft N formulations, solve each, and keep the majority outcome. |

Tables can be wide: for a matrix whose headers are index values, say so in the problem (for example, "the columns are agent IDs") and NL2Opt reshapes a copy. See [Wide tables](./how-it-works.md#wide-tables).

## Choose a model

- **Qwen3 8B** (`qwen3:8b`, the default) is about 5 GB and fits an 8 GB GPU at the default 8K context. It was more accurate than Qwen 2.5 Coder 7B on held-out NL4Opt problems.
- **Qwen 3.5 35B-A3B** (`ollama pull qwen3.5:35b-a3b`, about 22 GB) is markedly better on problems with data files: on MIPLIB-NL development instances it produced a solvable model about twice as often as Qwen3 8B. It is a mixture-of-experts model with about 3B active parameters. On an 8 GB GPU with 32 GB of RAM it splits between GPU and RAM; a 40-instance benchmark run took 101 minutes, against 57 for Qwen3 8B. NL2Opt gives Qwen 3.5 models a 16K context and twice the draft token budget.

Any other installed Ollama model works with `--model`.

## Reference documents

Install the retrieval dependencies and the local embedding model once:

```bash
python -m pip install -r requirements-rag.txt
ollama pull nomic-embed-text
python -m src formulate --file problem.txt --data parts=parts.csv --rag handbook.pdf --rag policy.md --review-formulation --solve
```

The documents are split, embedded locally, and indexed in memory for that request; up to four passages, with their source filename and PDF page, go into planning, drafting, and review. Tables still go to the compiler, not the index. Use a PDF with a text layer, or extract the text of a scanned document first.

## What it can model

The schema handles scalar and indexed variables; continuous, integer, and binary decisions; linear objectives and constraints; and sums over explicit or file-backed sets and sparse relations. Write variable bounds as constraints. Nonlinear expressions and strict inequalities are not supported. The compiler proves that a formulation is well formed, not that it says what you meant, so check the algebra before relying on a result.
