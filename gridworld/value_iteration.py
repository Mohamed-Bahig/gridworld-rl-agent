import json
from pathlib import Path

if not __package__:
    from _script import script_package
    __package__ = script_package()

from .environment import (
    GAMMA, THETA, ROWS, COLS, ACTIONS, MOVES, ARROWS, CASES,
    make_grid, is_terminal, move, transitions, bellman_backup, greedy_policy, initial_values,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / 'results'


def load_vi_results():
    with (RESULTS_DIR / 'vi_results.json').open() as f:
        return json.load(f)


def value_iteration(grid):
    V = initial_values(grid)
    iterations = 0
    while True:
        iterations += 1
        new_V = [row[:] for row in V]
        delta = 0
        for r in range(ROWS):
            for c in range(COLS):
                if is_terminal(r, c):
                    continue
                best = max(bellman_backup(grid, V, r, c, a) for a in ACTIONS)
                new_V[r][c] = best
                delta = max(delta, abs(best - V[r][c]))
        V = new_V
        if delta < THETA:
            break
    return V, iterations


def print_values(V):
    for row in V:
        print('  '.join('%8.2f' % v for v in row))


def print_policy(policy):
    for row in policy:
        print('  '.join(ARROWS[a] for a in row))


def check_transitions():
    print('Check: Up from bottom-left corner (4,0)')
    print(transitions(4, 0, 'U'))
    print('Check: Left from top-middle (0,2)')
    print(transitions(0, 2, 'L'))
    print()


def main():
    check_transitions()
    results = []
    for r1, r2 in CASES:
        grid = make_grid(r1, r2)
        V, iterations = value_iteration(grid)
        policy = greedy_policy(grid, V)
        print('=' * 45)
        print('R1 = %d, R2 = %d   (converged in %d iterations)' % (r1, r2, iterations))
        print('\nValues:')
        print_values(V)
        print('\nPolicy:')
        print_policy(policy)
        print()
        results.append({
            'R1': r1,
            'R2': r2,
            'iterations': iterations,
            'values': [[round(v, 4) for v in row] for row in V],
            'policy': policy
        })
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / 'vi_results.json').open('w') as f:
        json.dump(results, f, indent=2)
    print('Results saved to results/vi_results.json')


if __name__ == '__main__':
    main()
