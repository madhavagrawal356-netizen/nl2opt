import unittest

from src.consensus import SAMPLE_TEMPERATURE, formulate_by_vote, outcome_key


def fake_generation(outcomes):
    """generate() returning a model whose 'solution' is the next scripted outcome (or raising it)."""
    calls = []

    def generate(*, temperature, seed):
        calls.append((temperature, seed))
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return f"problem{seed}", outcome

    return generate, calls


def solve(model, time_limit=None):
    return model


def optimal(value):
    return {"status": "optimal", "objective": value}


class ConsensusTest(unittest.TestCase):
    def test_one_sample_is_the_greedy_pipeline(self):
        generate, calls = fake_generation([optimal(3)])
        problem, _, solution, votes = formulate_by_vote(generate, samples=1, solve=solve)
        self.assertEqual((problem, solution["objective"], calls), ("problem0", 3, [(0, 0)]))
        self.assertEqual(votes, [{"sample": 0, "outcome": "optimal:3"}])

    def test_majority_outcome_wins_over_the_greedy_sample(self):
        generate, calls = fake_generation([optimal(5), optimal(4.0000001), ValueError("bad draft"), optimal(4)])
        problem, _, solution, votes = formulate_by_vote(generate, samples=5, solve=solve)
        self.assertEqual(problem, "problem1")
        self.assertEqual(outcome_key(solution), "optimal:4")
        self.assertEqual(calls[1], (SAMPLE_TEMPERATURE, 1))
        self.assertIn("bad draft", votes[2]["error"])

    def test_sampling_stops_at_a_strict_majority_and_ties_keep_the_first(self):
        generate, calls = fake_generation([optimal(2), optimal(2), optimal(9)])
        formulate_by_vote(generate, samples=3, solve=solve)
        self.assertEqual(len(calls), 2)
        generate, _ = fake_generation([optimal(7), {"status": "infeasible", "objective": None}])
        self.assertEqual(formulate_by_vote(generate, samples=2, solve=solve)[0], "problem0")

    def test_disagreement_is_settled_by_the_escalated_draft(self):
        generate, calls = fake_generation([optimal(5), optimal(4), optimal(3)])
        escalated = []
        problem, _, solution, votes = formulate_by_vote(
            generate, samples=3, solve=solve, escalate=lambda: escalated.append(1) or ("thought", optimal(4)))
        self.assertEqual((problem, solution["objective"], len(calls), escalated), ("thought", 4, 3, [1]))
        self.assertEqual(votes[-1], {"sample": "escalated", "outcome": "optimal:4"})

    def test_majority_needs_no_escalation_and_failed_escalation_keeps_the_plurality(self):
        generate, _ = fake_generation([optimal(2), optimal(2)])
        escalate = lambda: self.fail("a majority must not escalate")  # noqa: E731
        self.assertEqual(formulate_by_vote(generate, samples=3, solve=solve, escalate=escalate)[0], "problem0")

        def broken():
            raise RuntimeError("timeout")

        generate, _ = fake_generation([optimal(5), optimal(4), optimal(3)])
        problem, _, _, votes = formulate_by_vote(generate, samples=3, solve=solve, escalate=broken)
        self.assertEqual(problem, "problem0")
        self.assertIn("timeout", votes[-1]["error"])

    def test_all_failed_samples_raise_the_first_error(self):
        generate, _ = fake_generation([RuntimeError("first"), ValueError("second")])
        with self.assertRaisesRegex(RuntimeError, "first"):
            formulate_by_vote(generate, samples=2, solve=solve)


if __name__ == "__main__":
    unittest.main()
