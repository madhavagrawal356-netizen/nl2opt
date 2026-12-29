# NL2Opt

Describe an optimization problem in plain English; get a checked linear or mixed-integer model and its optimal solution.

NL2Opt has a language model write the formulation, then validates and compiles it with [Pyomo](https://www.pyomo.org/) and solves it with [HiGHS](https://highs.dev/). The model writes algebra, not data: attached tables are read by the compiler, and the model sees only their names and columns. NL2Opt runs on your own computer with [Ollama](https://ollama.com), or in the browser with an API key from a model host.

With the open-weight Qwen3 8B model running on a laptop, NL2Opt solves **76.3%** of the held-out test problems in the [NL4Opt](https://arxiv.org/abs/2303.08233) benchmark correctly.

**[Try it in your browser](https://nl2opt-mk5mjmfpbpkpsdsxnjh4ma.streamlit.app/)** · [Run it locally](#run-it-locally) · [How it works](#how-it-works) · [Results](#results) · [Docs](#documentation)

## Example

> A help desk hires full-time staff at 100 dollars per day, each covering 8 hours, and part-time staff at 55 dollars per day, each covering 4 hours. It needs at least 30 hours of coverage per day and at least one full-time employee. Staff counts are whole numbers. Minimize the daily cost.

Qwen3 8B wrote this formulation:

```text
minimize  100 full_time + 55 part_time
subject to
  coverage:       8 full_time + 4 part_time >= 30
  full_time_min:  full_time >= 1
  full_time, part_time: nonnegative integers
```

HiGHS solved it to optimality: **400 dollars a day**, with 4 full-time staff and no part-time staff. With fractional staff the cost would be 375, so the "whole numbers" in the request matter, and the formulation kept them.

## Features

- **Plain-language input** for linear and mixed-integer programs: continuous, integer, and binary decisions, sums over sets, and sparse relations.
- **Your data stays out of the prompt.** Attach CSV or JSON tables; the model gets each table's name and column names, never its rows.
- **Checked before solving.** Every draft is validated against a typed schema and compiled. Errors go back to the model, for up to three drafts.
- **Review.** A second pass compares the formulation with your text and repairs errors in single expressions. Findings it cannot resolve are shown as warnings next to the solution. It is on by default in the web app and turned on with `--review-formulation` on the command line.
- **Safe to run.** The model's algebra is parsed, never executed.
- **Open models.** Qwen models by default, locally through Ollama or hosted through OpenRouter, Together AI, Groq, or any OpenAI-compatible API.
- **Reference documents.** On the command line, NL2Opt can retrieve passages from PDF, text, or Markdown documents.

## Use the web app

Open [the web app](https://nl2opt-mk5mjmfpbpkpsdsxnjh4ma.streamlit.app/). It needs your own API key from a model host; nothing to install.

1. Get an API key from a model host, such as [OpenRouter](https://openrouter.ai).
2. In the sidebar, choose the host and paste your key. The app lists the host's models, Qwen first, and preselects `qwen/qwen3.5-35b-a3b` when it is available.
3. Describe your problem, or start from an example. If it refers to tables, upload them and use the names shown under the uploader.
4. Select **Formulate and solve**.

You get the solver status and objective, the algebra, the variable values, and the formulation as JSON to download. Read the algebra before relying on the answer: a language model can misread a problem even when the review finds nothing.

**Your key and your data.** Your key is kept only in your browser session, sent only to the host you chose, and never stored, logged, or shown in errors. Your problem text goes to that host. Uploaded tables are read on the app's server, and only their names and column names reach the model. Runs are billed by the host to your key; with `qwen/qwen3.5-35b-a3b` on OpenRouter ($0.14 per million input tokens and $1.00 per million output tokens in December 2026), a run costs a few cents at most.

**Limits.** Problem text up to 12,000 characters; up to 8 CSV or JSON files of 5 MB each; up to 200,000 variables and 200,000 constraints; 30 seconds of solver time; one run every 10 seconds and 30 an hour.

## Run it locally

Install [Ollama](https://ollama.com/download) and Python 3.12 or 3.13, then, from a clone of this repository:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
ollama pull qwen3:8b
```

Formulate and solve a problem:

```bash
python -m src formulate --review-formulation --solve --text "A help desk hires full-time staff at 100 dollars per day, each covering 8 hours, and part-time staff at 55 dollars per day, each covering 4 hours. It needs at least 30 hours of coverage per day and at least one full-time employee. Staff counts are whole numbers. Minimize the daily cost."
```

Refer to tables by name and pass each with `--data` (the expected cost here is 125):

```bash
python -m src formulate --review-formulation --solve \
  --text "Ship goods from plants to markets at minimum total cost. The plants table gives each plant's supply, the markets table gives each market's demand, and the shipping_costs table gives the cost per unit shipped from each plant to each market." \
  --data plants=benchmarks/evals/plants.csv \
  --data markets=benchmarks/evals/markets.csv \
  --data shipping_costs=benchmarks/evals/shipping_costs.csv
```

Or start the web app on your machine, where the sidebar also offers your local Ollama models:

```bash
python -m streamlit run streamlit_app.py
```

For problems with data files, Qwen 3.5 35B-A3B (`ollama pull qwen3.5:35b-a3b`, about 22 GB) is markedly more accurate than the default Qwen3 8B (about 5 GB). The [command-line guide](./docs/cli.md) covers every option, saved formulations, model choice, and reference documents.

## How it works

```mermaid
flowchart LR
    A[Problem text] --> P[Plan]
    T[Tables: names and columns] --> P
    P --> D[Draft algebra]
    D --> V[Validate and compile]
    V -->|Error| D
    V --> R[Review against the text]
    R -->|Changes needed| D
    R --> S[Solve with HiGHS]
```

1. **Plan.** The model proposes the sets, parameters, decisions, objective, and constraints.
2. **Draft.** It writes the formulation, constrained by a JSON schema. With review on, it writes compact algebra such as `sum(cost[p,m] * ship[p,m] for p in plants for m in markets)`. Sets and parameters for your tables are declared from the data, so the model cannot invent table values.
3. **Validate and compile.** A restricted parser reads the algebra without executing it. The compiler checks every name, index, and data binding, and that the model is linear, then builds it in Pyomo.
4. **Review.** A second pass compares readable algebra with the request and can ask for a revised draft. Deterministic checks catch, for example, a constraint that forces variables to zero or an objective that drops stated weights.
5. **Solve.** HiGHS returns the status, objective, and variable values.

[How NL2Opt works](./docs/how-it-works.md) has the details.

## Results

On [NL4Opt](https://arxiv.org/abs/2303.08233), a benchmark of LP and MILP word problems, with Qwen3 8B through local Ollama and review turned on (one run per split):

| Split | Correct | Correct up to integrality |
| --- | ---: | ---: |
| Dev (79 problems) | 68 (86.1%) | 73 (92.4%) |
| Test (152 problems) | **116 (76.3%)** | 123 (80.9%) |

NL2Opt was tuned on the dev split only, so the test row is the fair estimate. "Up to integrality" also counts formulations that match once integer and continuous decisions are swapped, since the benchmark's labels disagree about whether counts are integers. [Benchmarks](./docs/benchmarks.md) explains how to reproduce these numbers and how to run the built-in eval set and MIPLIB-NL.

## Limitations

- Objectives and constraints must be linear. Nonlinear terms and strict inequalities are not supported; `min`, `max`, and `abs` are rejected with a suggested linear rewrite.
- The compiler proves that a formulation is well formed, not that it says what you meant. Check the algebra before relying on a result.
- The results above come from local Ollama; hosted models have not been benchmarked.
- Reference documents need local Ollama and the command line.

## Documentation

- [Command-line guide](./docs/cli.md): every option, saved formulations, model choice, and reference documents.
- [How NL2Opt works](./docs/how-it-works.md): the pipeline, compact algebra, index rules, and review.
- [Benchmarks](./docs/benchmarks.md): the eval set, NL4Opt, and MIPLIB-NL.
- [Run your own web app](./docs/self-hosting.md): local use, deployment, model hosts, and limits.
- [Fine-tuning a drafting model](./docs/fine-tuning.md): experimental.

## Development

The unit tests mock every model call, so they need no Ollama server or API key. GitHub Actions runs them on every push.

```bash
python -m unittest discover -s tests -v
```

## License

NL2Opt is released under the [MIT License](./LICENSE). The NL4Opt and MIPLIB-NL datasets are not included and keep their own licenses.
