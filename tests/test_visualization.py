import json
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from gridworld.visualization import ARROWS, plot_case

ROOT = Path(__file__).resolve().parents[1]


class VisualizationTests(unittest.TestCase):
    def test_four_figures_show_values_and_policy(self):
        cases = json.loads((ROOT / 'results' / 'vi_results.json').read_text())
        self.assertEqual(len(cases), 4)
        for case in cases:
            with self.subTest(case=(case['R1'], case['R2'])):
                fig = plot_case(case)
                try:
                    ax = fig.axes[0]
                    self.assertEqual(len(ax.texts), 25)
                    self.assertEqual(ax.images[0].get_array().tolist(), case['values'])
                    for text in ax.texts:
                        c, r = text.get_position()
                        action = case['policy'][r][c]
                        if action == 'X':
                            label = 'R1 (X)' if c == 0 else 'R2 (X)'
                        else:
                            label = ARROWS[action]
                        self.assertEqual(text.get_text(), f"{label}\n{case['values'][r][c]:.2f}")
                finally:
                    plt.close(fig)
                path = ROOT / 'results' / 'figures' / f"case_{case['R1']}_{case['R2']}.png"
                with Image.open(path) as image:
                    self.assertEqual(image.format, 'PNG')
                    self.assertGreater(image.width, 500)
                    image.verify()


if __name__ == '__main__':
    unittest.main()
