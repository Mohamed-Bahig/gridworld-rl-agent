GAMMA = 0.95
THETA = 1e-6
ROWS = 5
COLS = 5
ACTIONS = ['U', 'D', 'L', 'R']
MOVES = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
ARROWS = {'U': '^', 'D': 'v', 'L': '<', 'R': '>', 'X': 'X'}

CASES = [(100, 110), (10, 100), (1, 10), (10, 15)]


def make_grid(r1, r2):
    grid = [[r1, 1, 0, -1, r2]]
    for _ in range(ROWS - 1):
        grid.append([2, 1, 0, -1, -2])
    return grid


def is_terminal(r, c):
    return r == 0 and (c == 0 or c == COLS - 1)


def initial_values(grid):
    values = [[0.0] * COLS for _ in range(ROWS)]
    values[0][0] = grid[0][0]
    values[0][COLS - 1] = grid[0][COLS - 1]
    return values


def move(r, c, a):
    dr, dc = MOVES[a]
    nr = r + dr
    nc = c + dc
    if nr < 0 or nr >= ROWS or nc < 0 or nc >= COLS:
        return r, c
    return nr, nc


def transitions(r, c, a):
    if is_terminal(r, c):
        if a != 'X':
            raise ValueError('Terminal states only allow Exit (X).')
        return []  # Exit ends the episode, so there is no next state.
    if a not in ACTIONS:
        raise ValueError('Nonterminal states require a movement action.')

    result = [(0.7, move(r, c, a))]
    for other in ACTIONS:
        if other != a:
            result.append((0.1, move(r, c, other)))
    return result


def bellman_backup(grid, V, r, c, a):
    total = 0
    for p, (nr, nc) in transitions(r, c, a):
        total += p * V[nr][nc]
    return grid[r][c] + GAMMA * total


def greedy_policy(grid, V):
    policy = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            if is_terminal(r, c):
                row.append('X')
                continue
            best_a = None
            best_v = None
            for a in ACTIONS:
                v = bellman_backup(grid, V, r, c, a)
                if best_v is None or v > best_v:
                    best_v = v
                    best_a = a
            row.append(best_a)
        policy.append(row)
    return policy
