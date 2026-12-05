"""Examples at the inclusive model and story thresholds."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from analyze_paper2_b4_strict import classify_clusters

class SharedClustersTest(unittest.TestCase):
    def test_imbalanced_and_threshold_cases(self):
        original, strict = classify_clusters({
            'imbalanced': {'a': 20, 'b': 1, 'c': 1, 'd': 1},
            'boundary': {'a': 3, 'b': 3, 'c': 3, 'd': 3},
            'three_qualified': {'a': 8, 'b': 3, 'c': 3, 'd': 2},
            'five_models': {'a': 3, 'b': 3, 'c': 3, 'd': 3, 'e': 1},
        })
        self.assertEqual(original, {'imbalanced', 'boundary', 'three_qualified', 'five_models'})
        self.assertEqual(strict, {'boundary', 'five_models'})

if __name__ == '__main__':
    unittest.main()
