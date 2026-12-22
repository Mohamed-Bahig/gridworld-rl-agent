import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if not __package__:
    from _script import script_package
    __package__ = script_package()

from .environment import ROWS, COLS, is_terminal
from .value_iteration import RESULTS_DIR, load_vi_results

ARROWS = {'U': '\u2191', 'D': '\u2193', 'L': '\u2190', 'R': '\u2192'}
FIGURES_DIR = RESULTS_DIR / 'figures'


def plot_case(case):
    values = case['values']
    policy = case['policy']
    r1, r2 = case['R1'], case['R2']

    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    heatmap = ax.imshow(values, cmap='YlGnBu')
    for r in range(ROWS):
        for c in range(COLS):
            if is_terminal(r, c):
                label = 'R1 (X)' if c == 0 else 'R2 (X)'
            else:
                label = ARROWS[policy[r][c]]
            text = f'{label}\n{values[r][c]:.2f}'
            color = 'white' if heatmap.norm(values[r][c]) > 0.57 else 'black'
            ax.text(c, r, text, ha='center', va='center', color=color, fontsize=13)

    ax.set_title(f'Optimal policy and values (R1 = {r1}, R2 = {r2})', pad=14)
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.set_xticks([c - 0.5 for c in range(COLS + 1)], minor=True)
    ax.set_yticks([r - 0.5 for r in range(ROWS + 1)], minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    fig.colorbar(heatmap, ax=ax, label='Expected discounted return', shrink=0.8)
    return fig


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for case in load_vi_results():
        fig = plot_case(case)
        output = FIGURES_DIR / f"case_{case['R1']}_{case['R2']}.png"
        fig.savefig(output, dpi=160)
        plt.close(fig)
        print(f'Saved {output.name}')


if __name__ == '__main__':
    main()
