import json
import random
import unittest
from pathlib import Path
from collections import Counter

from gridworld.environment import CASES, GAMMA, make_grid, transitions, greedy_policy
from gridworld.simulator import (
    START_STATE, EPISODES, MAX_STEPS, make_policy_transitions,
    sample_next_state, simulate_episode, simulate_policy,
)
from gridworld.value_iteration import value_iteration

ROOT = Path(__file__).resolve().parents[1]


class FixedRandom:
    def random(self):
        return 0.0


class SimulationTests(unittest.TestCase):
    def test_terminal_exit_reward(self):
        for r1, r2 in CASES:
            grid = make_grid(r1, r2)
            self.assertEqual(simulate_episode(grid, {}, FixedRandom(), (0, 0)), (r1, 1, 'R1'))
            self.assertEqual(simulate_episode(grid, {}, FixedRandom(), (0, 4)), (r2, 1, 'R2'))

    def test_discount_and_exit(self):
        grid = make_grid(100, 110)
        moves = {(0, 1): [(1.0, (0, 0))]}
        total, steps, outcome = simulate_episode(grid, moves, FixedRandom(), (0, 1))
        self.assertAlmostEqual(total, 1 + GAMMA * 100)
        self.assertEqual((steps, outcome), (2, 'R1'))

    def test_episode_limit(self):
        grid = make_grid(100, 110)
        moves = {(0, 1): [(1.0, (0, 0))]}
        self.assertEqual(simulate_episode(grid, moves, FixedRandom(), (0, 1), 1), (1.0, 1, 'timeout'))
        moves = {(4, 0): [(1.0, (4, 0))]}
        total, steps, outcome = simulate_episode(grid, moves, FixedRandom(), (4, 0), 3)
        self.assertAlmostEqual(total, 2 + 2 * GAMMA + 2 * GAMMA ** 2)
        self.assertEqual((steps, outcome), (3, 'timeout'))

    def test_sampled_movement_probabilities(self):
        rng = random.Random(42)
        outcomes = transitions(2, 2, 'U')
        samples = Counter(sample_next_state(outcomes, rng) for _ in range(10_000))
        for probability, state in outcomes:
            self.assertAlmostEqual(samples[state] / 10_000, probability, delta=0.02)

    def test_repeatable_simulation_for_all_cases(self):
        for r1, r2 in CASES:
            with self.subTest(case=(r1, r2)):
                grid = make_grid(r1, r2)
                values, _ = value_iteration(grid)
                policy = greedy_policy(grid, values)
                self.assertEqual(len(make_policy_transitions(policy)), 23)
                first = simulate_policy(grid, policy, episodes=30)
                second = simulate_policy(grid, policy, episodes=30)
                self.assertEqual(first, second)
                self.assertEqual(sum(first['outcome_counts'].values()), 30)
                self.assertAlmostEqual(sum(first['outcome_percentages'].values()), 100)

    def test_full_simulation_results(self):
        results = json.loads((ROOT / 'results' / 'simulation_results.json').read_text())
        vi = json.loads((ROOT / 'results' / 'vi_results.json').read_text())
        self.assertEqual([(result['R1'], result['R2']) for result in results], CASES)
        for result, solution in zip(results, vi):
            with self.subTest(case=(result['R1'], result['R2'])):
                self.assertEqual(result['episodes'], EPISODES)
                self.assertEqual(sum(result['outcome_counts'].values()), EPISODES)
                self.assertAlmostEqual(sum(result['outcome_percentages'].values()), 100)
                self.assertLessEqual(result['average_steps'], MAX_STEPS)
                row, col = START_STATE
                self.assertEqual(result['expected_value'], solution['values'][row][col])
                difference = abs(result['average_return'] - result['expected_value'])
                self.assertLessEqual(difference, 4 * result['return_standard_error'] + 0.001)


if __name__ == '__main__':
    unittest.main()
