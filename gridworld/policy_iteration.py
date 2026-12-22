import json
import random
import time

if not __package__:
    from _script import script_package
    __package__ = script_package()

from .environment import (
    ACTIONS, CASES, ROWS, COLS, THETA, make_grid, bellman_backup,
    greedy_policy, is_terminal, initial_values,
)
from .value_iteration import (
    RESULTS_DIR, value_iteration, print_values, print_policy, load_vi_results,
)

SEED = 42
TEST_SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]


def random_policy(seed):
    rng = random.Random(seed)
    policy = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if is_terminal(r, c):
                row.append('X')
            else:
                row.append(rng.choice(ACTIONS))
        policy.append(row)
    return policy


def evaluate_policy(grid, policy):
    V = initial_values(grid)
    while True:
        delta = 0
        for r in range(ROWS):
            for c in range(COLS):
                if is_terminal(r, c):
                    continue
                new_value = bellman_backup(grid, V, r, c, policy[r][c])
                delta = max(delta, abs(new_value - V[r][c]))
                V[r][c] = new_value
        if delta < THETA:
            return V


def policy_iteration(grid, seed):
    policy = random_policy(seed)
    rounds = 0
    while True:
        rounds += 1
        V = evaluate_policy(grid, policy)
        new_policy = greedy_policy(grid, V)
        if new_policy == policy:
            return V, policy, rounds
        policy = new_policy


def main():
    vi_results = {(case['R1'], case['R2']): case for case in load_vi_results()}

    print('Random starting policy (seed %d):' % SEED)
    print_policy(random_policy(SEED))

    results = []
    for r1, r2 in CASES:
        grid = make_grid(r1, r2)
        vi_result = vi_results[(r1, r2)]

        start = time.perf_counter()
        V, policy, rounds = policy_iteration(grid, SEED)
        pi_time = time.perf_counter() - start

        # Rerun Value Iteration to measure its runtime under the same conditions.
        start = time.perf_counter()
        value_iteration(grid)
        vi_time = time.perf_counter() - start

        # compare with Student 1's results
        same_policy = policy == vi_result['policy']
        max_diff = 0
        for r in range(ROWS):
            for c in range(COLS):
                diff = abs(V[r][c] - vi_result['values'][r][c])
                max_diff = max(max_diff, diff)

        # seed test
        seed_rounds = []
        all_same = True
        for seed in TEST_SEEDS:
            _, other_policy, other_rounds = policy_iteration(grid, seed)
            seed_rounds.append(other_rounds)
            if other_policy != policy:
                all_same = False

        print('=' * 45)
        print('R1 = %d, R2 = %d' % (r1, r2))
        print('\nValues:')
        print_values(V)
        print('\nPolicy:')
        print_policy(policy)
        print('\nPI rounds:', rounds)
        print('VI iterations:', vi_result['iterations'])
        print('PI time: %.2f ms' % (pi_time * 1000))
        print('VI time: %.2f ms' % (vi_time * 1000))
        print('Same policy as VI:', same_policy)
        print('Biggest value difference: %.6f' % max_diff)
        print('Seed test, same policy for all seeds:', all_same)
        print('Rounds per seed:', seed_rounds)

        results.append({'R1': r1, 'R2': r2, 'rounds': rounds,
                        'values': [[round(v, 4) for v in row] for row in V],
                        'policy': policy})

    with (RESULTS_DIR / 'pi_results.json').open('w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
