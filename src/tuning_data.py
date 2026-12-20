"""Build a reproducible, compiler-checked pilot corpus without benchmark data."""

import argparse
import json
import random
from itertools import permutations, product
from pathlib import Path

from .compact_expressions import COMPACT_EXPRESSION_SYNTAX, compact_draft_schema, expand_compact_expressions
from .compiler import PyomoCompiler
from .parser import SYSTEM_PROMPT
from .schema import OptimizationProblem
from .solver import solve_model


def problem(name, sense, objective, variables, constraints, *, sets=(), parameters=(), kind="MILP"):
    return {"name": name, "problem_type": kind, "sets": list(sets), "parameters": list(parameters),
            "variables": variables, "objective": {"sense": sense, "expression": objective},
            "constraints": constraints}


def variable(name, domain, *axes):
    return {"name": name, "domain": domain, "index_sets": axes}


def constraint(name, expression, *scope):
    return {"name": name, "expression": expression, "indices": [i for i, _ in scope],
            "index_sets": [axis for _, axis in scope]}


def coefficient(name, axes, rows):
    return {"name": name, "index_sets": axes,
            "values": [{"indices": keys, "value": value} for keys, value in rows]}


def production(rng):
    minutes, hours, limit = rng.randint(8, 24), rng.randint(1, 4), rng.randint(1, 6)
    a, b = rng.randint(2, 8), rng.randint(2, 8)
    p, q = rng.randint(2, 15), rng.randint(2, 15)
    text = (f"A workshop has {minutes} machine minutes and {hours} packing slots. A kit takes {a} minutes, "
            f"one slot and earns {p}. A crate takes {b} minutes, no slots and earns {q}. "
            f"Sell at most {limit} crates. Maximize earnings using nonnegative whole quantities.")
    draft = problem("Workshop", "maximize", f"{p}*kits + {q}*crates",
                    [variable(name, "nonnegative_integer") for name in ("kits", "crates")],
                    [constraint("machine", f"{a}*kits + {b}*crates <= {minutes}"),
                     constraint("packing", f"kits <= {hours}"), constraint("orders", f"crates <= {limit}")])
    return text, draft, max(p*i + q*j for i in range(hours + 1) for j in range(limit + 1) if a*i + b*j <= minutes)


def selection(rng):
    size, capacity = rng.randint(3, 5), rng.randint(5, 15)
    weights = [rng.randint(2, 8) for _ in range(size)]
    gains = [rng.randint(1, 12) for _ in range(size)]
    text = (f"A display can hold {capacity} kg. In order, the candidate objects weigh {weights} kg and "
            f"give scores {gains}. Choose each object at most once and maximize the total score.")
    items = [f"object_{i+1}" for i in range(size)]
    draft = problem("Display selection", "maximize", "sum(score[i]*picked[i] for i in items)",
                    [variable("picked", "binary", "items")],
                    [constraint("weight_limit", f"sum(weight[i]*picked[i] for i in items) <= {capacity}")],
                    sets=[{"name": "items", "elements": items}],
                    parameters=[coefficient(name, ["items"], (((item,), value) for item, value in zip(items, vals)))
                                for name, vals in (("weight", weights), ("score", gains))])
    oracle = max(sum(g*b for g, b in zip(gains, pick)) for pick in product((0, 1), repeat=size)
                 if sum(w*b for w, b in zip(weights, pick)) <= capacity)
    return text, draft, oracle


def assignment(rng):
    size = rng.randint(2, 3)
    jobs = [f"J{i+1}" for i in range(size)]
    staff = [f"S{i+1}" for i in range(size)]
    costs = [[rng.randint(1, 13) for _ in staff] for _ in jobs]
    text = (f"Assign jobs {jobs} to staff {staff}, exactly one person per job and at most one job per person. "
            f"Cost matrix in that job and staff order: {costs}. Minimize total cost.")
    draft = problem("Job assignment", "minimize", "sum(cost[i,j]*assign[i,j] for i in jobs for j in staff)",
                    [variable("assign", "binary", "jobs", "staff")],
                    [constraint("coverage", "sum(assign[i,j] for j in staff) == 1", ("i", "jobs")),
                     constraint("load", "sum(assign[i,j] for i in jobs) <= 1", ("j", "staff"))],
                    sets=[{"name": "jobs", "elements": jobs}, {"name": "staff", "elements": staff}],
                    parameters=[coefficient("cost", ["jobs", "staff"],
                                (((job, person), costs[i][j])
                                 for i, job in enumerate(jobs) for j, person in enumerate(staff)))])
    return text, draft, min(sum(costs[i][j] for i, j in enumerate(order)) for order in permutations(range(size)))


def transportation(rng):
    supply_a, supply_b = rng.randint(3, 8), rng.randint(3, 8)
    demand_a = rng.randint(2, supply_a + supply_b - 2)
    demand_b = supply_a + supply_b - demand_a
    a, b, c, d = (rng.randint(1, 9) for _ in range(4))
    text = (f"East and West can supply up to {supply_a} and {supply_b} respectively. North and South "
            f"need exactly {demand_a} and {demand_b}. Unit shipment costs to North and South are "
            f"{a} and {b} from East, and {c} and {d} from West. Ship nonnegative real amounts at minimum total cost.")
    draft = problem("Shipping", "minimize", f"{a}*en+{b}*es+{c}*wn+{d}*ws",
                    [variable(name, "nonnegative_real") for name in ("en", "es", "wn", "ws")],
                    [constraint("east", f"en+es <= {supply_a}"), constraint("west", f"wn+ws <= {supply_b}"),
                     constraint("north", f"en+wn == {demand_a}"), constraint("south", f"es+ws == {demand_b}")],
                    kind="LP")
    low, high = max(0, demand_a - supply_b), min(supply_a, demand_a)
    return text, draft, min(a*x + b*(supply_a-x) + c*(demand_a-x) + d*(supply_b-demand_a+x) for x in (low, high))


def soft_target(rng):
    cap, target, weight = rng.randint(2, 8), rng.randint(3, 12), rng.randint(2, 9)
    text = (f"A pump can deliver at most {cap} units. It may fall short of its target of {target}; "
            f"each unit of shortage costs {weight}. Delivery is nonnegative and continuous. "
            "Minimize the shortage cost, with no penalty above the target.")
    return text, problem("Pump target", "minimize", f"{weight}*shortage",
                         [variable(name, "nonnegative_real") for name in ("delivery", "shortage")],
                         [constraint("capacity", f"delivery <= {cap}"),
                          constraint("target", f"delivery + shortage >= {target}")],
                         kind="LP"), weight*max(0, target-cap)


def parity(rng):
    size, parity_value = rng.randint(2, 6), rng.randrange(2)
    costs = [rng.randint(1, 12) for _ in range(size)]
    text = (f"Select a subset of devices with individual costs {costs}. Each may be selected at most once. "
            f"The total selected count must be {'odd' if parity_value else 'even'}. Minimize total cost.")
    devices = [f"D{i+1}" for i in range(size)]
    return text, problem("Device parity", "minimize", "sum(cost[i]*selected[i] for i in devices)",
                         [variable("selected", "binary", "devices"), variable("pair_count", "nonnegative_integer")],
                         [constraint("parity", f"sum(selected[i] for i in devices) == 2*pair_count + {parity_value}")],
                         sets=[{"name": "devices", "elements": devices}],
                         parameters=[coefficient("cost", ["devices"], (((i,), c) for i, c in zip(devices, costs)))]), (
                             min(costs) if parity_value else 0
                         )


def build(output, *, seed, train_per_family, heldout_per_family):
    rng = random.Random(seed)
    wire_schema = compact_draft_schema(OptimizationProblem.model_json_schema())
    output.mkdir(parents=True, exist_ok=True)
    seen = set()
    families = {"train": [production, selection, assignment, transportation], "heldout": [soft_target, parity]}
    for split, generators in families.items():
        count = train_per_family if split == "train" else heldout_per_family
        records = []
        for generator in generators:
            for index in range(count):
                text, draft, expected = generator(rng)
                while text in seen:
                    text, draft, expected = generator(rng)
                seen.add(text)
                typed = OptimizationProblem.model_validate(expand_compact_expressions(draft))
                result = solve_model(PyomoCompiler(typed).compile(), time_limit=5)
                if result["status"] != "optimal" or abs(result["objective"] - expected) > 1e-6:
                    raise ValueError(f"Compiler and independent oracle disagree for {generator.__name__}: {text}")
                prompt = {"formulation_schema": wire_schema, "compact_expression_syntax": COMPACT_EXPRESSION_SYNTAX,
                          "problem": text, "reference_context": "", "data_catalog": []}
                records.append({"id": f"{generator.__name__}-{index}", "family": generator.__name__,
                                "reference": expected, "messages": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": json.dumps(prompt, separators=(",", ":"))},
                                    {"role": "assistant", "content": json.dumps(draft, separators=(",", ":"))},
                                ]})
        (output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        print(f"{split}: {len(records)} verified examples", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-family", type=int, choices=range(1, 101), default=24)
    parser.add_argument("--heldout-per-family", type=int, choices=range(1, 101), default=12)
    args = parser.parse_args()
    build(args.output, seed=args.seed, train_per_family=args.train_per_family,
          heldout_per_family=args.heldout_per_family)
