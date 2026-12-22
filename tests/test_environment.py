import unittest
from collections import defaultdict

from gridworld.environment import (
    ACTIONS, CASES, ROWS, COLS, GAMMA, make_grid, is_terminal,
    transitions, bellman_backup, initial_values,
)


class EnvironmentTests(unittest.TestCase):
    def test_grid_and_terminals(self):
        for r1, r2 in CASES:
            with self.subTest(case=(r1, r2)):
                grid = make_grid(r1, r2)
                self.assertEqual(len(grid), ROWS)
                self.assertEqual(grid[0], [r1, 1, 0, -1, r2])
                self.assertEqual(grid[1:], [[2, 1, 0, -1, -2]] * 4)
                values = initial_values(grid)
                self.assertEqual(values[0], [r1, 0, 0, 0, r2])
                self.assertEqual(values[1:], [[0.0] * COLS for _ in range(ROWS - 1)])
                for c in (0, COLS - 1):
                    self.assertEqual(transitions(0, c, 'X'), [])
                    self.assertEqual(bellman_backup(grid, values, 0, c, 'X'), grid[0][c])
                    for action in ACTIONS:
                        with self.assertRaises(ValueError):
                            transitions(0, c, action)
                with self.assertRaises(ValueError):
                    transitions(2, 2, 'X')
        terminals = [(r, c) for r in range(ROWS) for c in range(COLS)
                     if is_terminal(r, c)]
        self.assertEqual(terminals, [(0, 0), (0, 4)])

    def test_movement_probabilities(self):
        expected = {'U': (1, 2), 'D': (3, 2), 'L': (2, 1), 'R': (2, 3)}
        for action in ACTIONS:
            with self.subTest(action=action):
                outcomes = dict((state, probability) for probability, state in transitions(2, 2, action))
                for direction, state in expected.items():
                    self.assertAlmostEqual(outcomes[state], 0.7 if direction == action else 0.1)

    def test_all_transitions_stay_inside_grid(self):
        for r in range(ROWS):
            for c in range(COLS):
                if is_terminal(r, c):
                    continue
                for action in ACTIONS:
                    with self.subTest(state=(r, c), action=action):
                        outcomes = transitions(r, c, action)
                        self.assertAlmostEqual(sum(p for p, _ in outcomes), 1.0)
                        for p, (nr, nc) in outcomes:
                            self.assertGreater(p, 0.0)
                            self.assertTrue(0 <= nr < ROWS and 0 <= nc < COLS)

    def test_wall_collision(self):
        outcomes = defaultdict(float)
        for probability, state in transitions(4, 0, 'L'):
            outcomes[state] += probability
        self.assertAlmostEqual(outcomes[(4, 0)], 0.8)
        self.assertAlmostEqual(outcomes[(3, 0)], 0.1)
        self.assertAlmostEqual(outcomes[(4, 1)], 0.1)

    def test_reward_when_leaving_state(self):
        for r1, r2 in CASES:
            grid = make_grid(r1, r2)
            values = [[0.0] * COLS for _ in range(ROWS)]
            values[0][0], values[0][4] = r1, r2
            self.assertAlmostEqual(bellman_backup(grid, values, 0, 1, 'L'), 1 + GAMMA * 0.7 * r1)
            self.assertAlmostEqual(bellman_backup(grid, values, 0, 3, 'R'), -1 + GAMMA * 0.7 * r2)


if __name__ == '__main__':
    unittest.main()
