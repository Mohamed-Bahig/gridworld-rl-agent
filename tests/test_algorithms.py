import json
import random
import unittest
from pathlib import Path

from gridworld.environment import (
    ACTIONS, CASES, ROWS, COLS, THETA, make_grid, is_terminal,
    bellman_backup, greedy_policy,
)
from gridworld.value_iteration import value_iteration
from gridworld.policy_iteration import policy_iteration, random_policy, TEST_SEEDS

ROOT = Path(__file__).resolve().parents[1]


class AlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solutions = {}
        for r1, r2 in CASES:
            grid = make_grid(r1, r2)
            values, iterations = value_iteration(grid)
            cls.solutions[(r1, r2)] = (grid, values, iterations, greedy_policy(grid, values))

    def test_value_iteration_converges_in_all_cases(self):
        for case, (grid, values, iterations, policy) in self.solutions.items():
            with self.subTest(case=case):
                self.assertGreater(iterations, 0)
                for r in range(ROWS):
                    for c in range(COLS):
                        if is_terminal(r, c):
                            self.assertEqual(values[r][c], grid[r][c])
                            self.assertEqual(policy[r][c], 'X')
                        else:
                            best = max(bellman_backup(grid, values, r, c, a) for a in ACTIONS)
                            self.assertLess(abs(best - values[r][c]), THETA)
                            self.assertIn(policy[r][c], ACTIONS)

    def test_policy_iteration_matches_value_iteration(self):
        for case, (grid, expected, _, expected_policy) in self.solutions.items():
            with self.subTest(case=case):
                values, policy, rounds = policy_iteration(grid, 42)
                self.assertGreater(rounds, 0)
                self.assertEqual(policy, expected_policy)
                for r in range(ROWS):
                    for c in range(COLS):
                        self.assertLess(abs(values[r][c] - expected[r][c]), 1e-4)

    def test_random_seed_agreement(self):
        state = random.getstate()
        self.assertEqual(random_policy(42), random_policy(42))
        self.assertEqual(random.getstate(), state)
        self.assertNotEqual(random_policy(1), random_policy(2))
        for case, (grid, _, _, expected_policy) in self.solutions.items():
            for seed in TEST_SEEDS:
                with self.subTest(case=case, seed=seed):
                    _, policy, _ = policy_iteration(grid, seed)
                    self.assertEqual(policy, expected_policy)

    def test_saved_results(self):
        for filename, count_key in [('vi_results.json', 'iterations'), ('pi_results.json', 'rounds')]:
            results = json.loads((ROOT / 'results' / filename).read_text())
            self.assertEqual([(case['R1'], case['R2']) for case in results], CASES)
            for case in results:
                key = (case['R1'], case['R2'])
                _, values, _, policy = self.solutions[key]
                self.assertEqual(case['policy'], policy)
                self.assertGreater(case[count_key], 0)
                for r in range(ROWS):
                    for c in range(COLS):
                        self.assertLess(abs(case['values'][r][c] - values[r][c]), 1e-4)


if __name__ == '__main__':
    unittest.main()
