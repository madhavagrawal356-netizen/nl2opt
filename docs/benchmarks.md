# Benchmarks

NL2Opt ships with a small eval set and runners for two public benchmarks. Each runner writes a JSON report, updated after every case, with the model, the generated formulation, its size, timings, the solver status, and the comparison with the reference. Matching a reference objective or status is strong evidence but not proof that two formulations are equivalent.

## Eval set

[src/evals.py](../src/evals.py) holds eight short problems with known answers: an LP, a binary selection, a diet, an integer staffing problem whose LP relaxation differs (400 against 375), a soft target, an infeasible request, and transportation and assignment problems read from [benchmarks/evals](../benchmarks/evals). [tests/test_evals.py](../tests/test_evals.py) checks every expected answer against an independent Pyomo model.

```bash
python -m src.evals --model qwen3:8b
NL2OPT_API_KEY=... python -m src.evals --base-url https://openrouter.ai/api/v1 --model qwen/qwen3.5-35b-a3b
```

The key comes from the `NL2OPT_API_KEY` environment variable rather than a flag, so it stays out of shell history. A hosted run costs a few cents.

## NL4Opt

[NL4Opt](https://arxiv.org/abs/2303.08233) problems are short LP and MILP word problems: every number is in the text, so no data files are involved. The runner expects the release with reference objectives from [CardinalOperations/NL4OPT](https://huggingface.co/datasets/CardinalOperations/NL4OPT) (`NL4OPT_with_optimal_solution.json`, 245 problems, CC BY-NC 4.0), which is not included here. Problems are numbered by line (`nl4opt-0001`, ...), and the model receives only the question text.

```bash
python -m src.nl4opt path/to/NL4OPT_with_optimal_solution.json --split dev --review-formulation --output nl4opt-dev.json
```

[benchmarks/nl4opt_split.json](../benchmarks/nl4opt_split.json) fixes 80 dev and 165 test problems (seeded; the runner checks the file's SHA-256). `--all`, `--first N`, and `--instances` select other subsets. A match uses a relative tolerance of `1e-4` and an absolute tolerance of `1e-6`, widened to half a unit in the reference's last printed decimal. The 14 problems labelled "No Best Solution" are scored separately: an infeasible or unbounded result is a `status_match`, anything else `unlabelled_reference`. For a mismatch, the report also re-solves the formulation with integrality flipped (`other_domains`): the labels are inconsistent about whether counts are integers, and this separates a domain disagreement from a structural error without changing the score.

### Results

Qwen3 8B through local Ollama, with `--review-formulation` and without thinking; one run per split. Changes to NL2Opt were tuned on the dev split only, so the test row is the fair estimate.

| Split (problems with a numeric reference) | Correct | Correct up to integrality |
| --- | ---: | ---: |
| Dev (79) | 68 (86.1%) | 73 (92.4%) |
| Test (152) | **116 (76.3%)** | 123 (80.9%) |

"Up to integrality" also counts a formulation that matches once its integer and continuous domains are swapped. On test, 143 of 152 drafts reached the solver; review stopped 8 of the other 9, and it now reports such findings as warnings instead. After that change, dev rose to 69 of 79; the test split has not been rerun. Several remaining dev mismatches are label errors (`nl4opt-0016`, `0080`, `0175`, and `0211`, whose reference is `-99999`); on dev, only two of the model's errors were neither label noise nor integrality.

The changes that mattered most were variable descriptions (so the reviewer can tell `x` from `y`), literal inline-set members, dropping constraint indices that cannot change a row, and the unused-number and forced-zero checks.

`--samples N` drafts N formulations, solves each, and keeps the majority outcome ([consensus](../src/consensus.py)). The first sample is the usual greedy draft; later ones vary planning and drafting (temperature 0.7, fixed seeds), and sampling stops once one outcome holds a majority. `--escalate-think` lets one thinking draft decide when no outcome does. On dev, three samples with escalation reached 69 of 79 (87.3%), one more than a single draft, in twice the time.

## MIPLIB-NL

[MIPLIB-NL](https://github.com/optsuite/MIPLIB-NL) describes MIPLIB instances in natural language, with their data as files. The model receives the problem description, instance parameters, the published data descriptions, and column names, but not the reference objective, formulation, or solver script.

[benchmarks/miplib_nl_split.json](../benchmarks/miplib_nl_split.json) fixes 40 dev and 40 held-out test instances, drawn with a recorded seed and upstream revision from the 184 instances with under 1 MB of data and a usable reference. A sparse checkout downloads just those instances (about 14 MB):

```bash
git clone --filter=blob:none --no-checkout https://github.com/optsuite/MIPLIB-NL.git miplib-nl
git -C miplib-nl sparse-checkout init --no-cone
python -c "import json; s=json.load(open('benchmarks/miplib_nl_split.json')); print('\n'.join(f'/dataset/{n}/' for n in s['dev']+s['test']))" | git -C miplib-nl sparse-checkout set --no-cone --stdin
git -C miplib-nl checkout 9f14ad1782eaa547f7dad982d1edb186321ffd88
python -m src.miplib_nl miplib-nl/dataset --split dev --review-formulation --output miplib-dev.json
```

Use `--instances NAME ...` for chosen instances or `--all` for every instance in a full clone, `--model` for the model, `--time-limit` for the HiGHS limit (60 seconds by default), and `--request-timeout` for each model request. One split takes 1 to 2 hours on an 8 GB laptop GPU.

A numeric match requires an optimal solver status and an objective within the same tolerances as NL4Opt. A time-limited incumbent is reported separately, even if it matches. Two diagnostics never change the score: `relaxed_result` re-solves a mismatched model without integrality, since some references (the `ab*` instances, for example) are LP relaxations of models whose text states yes/no decisions; and `unreviewed_result` solves the last compiled draft when a deterministic review check stops the run.
