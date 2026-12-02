"""Regression checks for Monte Carlo and multiple-testing p values."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import analyze_paper1
import analyze_paper2


class BootstrapPValues(unittest.TestCase):
    def test_zero_exceedances_have_finite_resolution(self):
        samples = np.linspace(-0.1, 0.1, 5000)
        for module in (analyze_paper1, analyze_paper2):
            p = module.summarize_boot(1.0, samples)["p_boot"]
            self.assertAlmostEqual(p, 1 / 5001)

    def test_holm_applies_to_finite_p_values(self):
        for module in (analyze_paper1, analyze_paper2):
            adjusted = module.holm_adjust([1 / 5001, 1 / 5001, 0.4])
            self.assertAlmostEqual(adjusted[0], 3 / 5001)
            self.assertAlmostEqual(adjusted[1], 3 / 5001)
            self.assertAlmostEqual(adjusted[2], 0.4)


if __name__ == "__main__":
    unittest.main()
