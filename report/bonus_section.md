## Bonus: Policy Iteration

We start from a random policy (seed 42). We then repeat two steps until the policy stops changing:

1. Policy evaluation: find V for the current policy using repeated sweeps (stop when the biggest change is below 1e-6).
2. Policy improvement: take the greedy policy with respect to V.

Random starting policy (X = terminal):

    X U U L X
    D D D U U
    R U U U D
    D U D R D
    R L U D R

### Comparison with Value Iteration

| R1, R2 | PI rounds | VI iterations | PI time (ms) | VI time (ms) | Same policy |
|---|---|---|---|---|---|
| 100, 110 | 4 | 54 | 5.7 | 4.5 | Yes |
| 10, 100 | 5 | 59 | 14.0 | 5.0 | Yes |
| 1, 10 | 4 | 281 | 17.9 | 23.0 | Yes |
| 10, 15 | 5 | 278 | 23.9 | 23.1 | Yes |

PI needs far fewer rounds than VI needs iterations, but each round is more expensive because it runs many evaluation sweeps. So fewer rounds does not always mean less time. The times come from a single run on a small grid, so they change from run to run.

The values from PI and VI differ by less than 0.0001.

### Seed test

We ran PI with seeds 1 to 8. For every case, all seeds reached the same final policy, in 3 to 5 rounds.

### Final policies (the values match Student 1's grids)

R1=100, R2=110

    X L R R X
    U L U U U
    U L U U U
    U L L U U
    U L L U U

R1=10, R2=100

    X R R R X
    R R R U U
    R U U U U
    U U U U U
    U U U U U

R1=1, R2=10 and R1=10, R2=15 (same policy)

    X D D L X
    D D L L L
    D L L L L
    D L L L L
    D L L L L
