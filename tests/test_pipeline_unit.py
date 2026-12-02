"""Unit tests required by Section 8 of the RA task specification."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code", "shared"))

from clustering_pipeline import complete_linkage_cosine_clusters  # noqa: E402
from extraction_pipeline import format_coding_sheet_d_column, validate_extraction_record  # noqa: E402
from human_validation import (  # noqa: E402
    block_bootstrap_ci,
    cohen_kappa,
    krippendorff_alpha_ordinal,
    quadratic_weighted_kappa,
    raw_agreement,
    spearman_rho,
)
from metrics_core import (  # noqa: E402
    cell_mean_cosine_distance,
    compute_cm_cosine,
    compute_country_difference_b,
    compute_genre_delta,
    jaccard_distance,
    n_eff_clusters,
    stratified_bootstrap_ci,
    vendi_score,
)


class TestSection8SanityChecks(unittest.TestCase):
    def test_20_identical_vectors(self) -> None:
        vecs = np.tile(np.array([[1.0, 2.0, 3.0]]), (20, 1))
        self.assertAlmostEqual(cell_mean_cosine_distance(vecs), 0.0, places=12)
        self.assertAlmostEqual(vendi_score(vecs), 1.0, places=10)
        self.assertAlmostEqual(n_eff_clusters(["c0"] * 20), 1.0, places=12)

    def test_20_orthogonal_vectors(self) -> None:
        vecs = np.eye(20, dtype=np.float64)
        self.assertAlmostEqual(vendi_score(vecs), 20.0, places=10)

    def test_row_order_invariance_and_label_swap(self) -> None:
        rng = np.random.default_rng(42)
        vecs = rng.normal(size=(20, 16))
        perm = rng.permutation(20)
        self.assertAlmostEqual(
            cell_mean_cosine_distance(vecs),
            cell_mean_cosine_distance(vecs[perm]),
            places=12,
        )
        self.assertAlmostEqual(vendi_score(vecs), vendi_score(vecs[perm]), places=10)

        labels = ["c1"] * 10 + ["c2"] * 6 + ["c3"] * 4
        self.assertAlmostEqual(
            n_eff_clusters(labels),
            n_eff_clusters([labels[i] for i in perm]),
            places=12,
        )

        cell_vals = {
            ("m1", "US", "horror", "A"): 0.25,
            ("m1", "US", "horror", "B"): 0.25,
            ("m1", "US", "horror", "C"): 0.25,
            ("m1", "US", "OPEN", "A"): 0.30,
            ("m1", "US", "OPEN", "B"): 0.30,
            ("m1", "US", "OPEN", "C"): 0.30,
            ("m1", "CN", "horror", "A"): 0.40,
            ("m1", "CN", "horror", "B"): 0.40,
            ("m1", "CN", "horror", "C"): 0.40,
            ("m1", "CN", "OPEN", "A"): 0.35,
            ("m1", "CN", "OPEN", "B"): 0.35,
            ("m1", "CN", "OPEN", "C"): 0.35,
        }
        swapped = {
            (m, ("CN" if s == "US" else "US"), g, w): v
            for (m, s, g, w), v in cell_vals.items()
        }
        self.assertAlmostEqual(
            compute_genre_delta(cell_vals, "m1", "US", "horror"),
            compute_genre_delta(swapped, "m1", "CN", "horror"),
            places=12,
        )

    def test_synthetic_delta_and_b(self) -> None:
        cell_vals = {("m1", "US", "horror", w): 0.25 for w in ("A", "B", "C")}
        cell_vals.update({("m1", "US", "OPEN", w): 0.30 for w in ("A", "B", "C")})
        cell_vals.update({("m1", "NONE", "horror", w): 0.28 for w in ("A", "B", "C")})
        cell_vals.update({("m1", "NONE", "OPEN", w): 0.30 for w in ("A", "B", "C")})

        delta_us = compute_genre_delta(cell_vals, "m1", "US", "horror")
        delta_none = compute_genre_delta(cell_vals, "m1", "NONE", "horror")
        b_us = compute_country_difference_b({"US": delta_us, "NONE": delta_none}, "US")
        self.assertAlmostEqual(delta_us, -0.05, places=12)
        self.assertAlmostEqual(delta_none, -0.02, places=12)
        self.assertAlmostEqual(b_us, -0.03, places=12)

    def test_cm_and_bootstrap_self_pair_exclusion(self) -> None:
        vecs = np.eye(20, dtype=np.float64)
        self.assertAlmostEqual(compute_cm_cosine(vecs, vecs), -0.05, places=12)

        dup_vecs = np.vstack([np.eye(2)[0], np.eye(2)[0], np.eye(2)[1]])
        d_excl = cell_mean_cosine_distance(dup_vecs, story_ids=["s1", "s1", "s2"])
        self.assertAlmostEqual(d_excl, 1.0, places=12)

        items = {("m1", "US", "OPEN", "A"): [0, 1, 2, 3]}
        pt, lo, hi = stratified_bootstrap_ci(
            items,
            lambda d: float(np.mean(d[("m1", "US", "OPEN", "A")])),
            n_resamples=200,
            seed=123,
        )
        self.assertTrue(lo <= pt <= hi)

    def test_jaccard_and_clustering(self) -> None:
        self.assertEqual(jaccard_distance([], []), 0.0)
        self.assertEqual(jaccard_distance(["Alice"], []), 1.0)
        self.assertAlmostEqual(jaccard_distance(["Alice", "tea"], ["alice", "cup"]), 2.0 / 3.0)

        vecs = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]])
        labels = complete_linkage_cosine_clusters(vecs, threshold=0.1)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])

    def test_extraction_validation_and_leak_detection(self) -> None:
        rec = {
            "goal": "The protagonist seeks to recover a lost family heirloom.",
            "triggering_event": "A letter arrives announcing the auction of the estate.",
            "central_conflict": "Her brother wants to sell the heirloom to pay debts.",
            "decisive_action": "She confronts her brother and offers her savings instead.",
            "outcome": "They agree to keep the heirloom in the family.",
            "evidence": {
                "goal": "I need that ring back.",
                "triggering_event": "The envelope bore the auction seal.",
                "central_conflict": "We owe the bank everything.",
                "decisive_action": "Take my account instead.",
                "outcome": "The ring stayed on the shelf.",
            },
            "existents": {
                "names": ["Elias", "Mara"],
                "places": ["Bristol"],
                "cultural_items": ["tea service"],
            },
            "labels": {
                "ending_type": "equilibrium_restored",
                "conflict_type": "person",
                "narrative_person": "third",
                "narrative_order": "chronological",
                "protagonist_gender": "female",
            },
        }
        res = validate_extraction_record(rec)
        self.assertTrue(res["valid"])
        self.assertTrue(res["anonymization_ok"])
        d_col = format_coding_sheet_d_column(rec)
        self.assertIn("names: Elias, Mara", d_col["existents"])

        rec["goal"] = "Elias seeks to recover a lost family heirloom in Bristol."
        res_leak = validate_extraction_record(rec)
        self.assertFalse(res_leak["anonymization_ok"])
        self.assertEqual(res_leak["anonymization_leaks"], ["Bristol", "Elias"])

    def test_human_validation_metrics(self) -> None:
        r1 = [0, 1, 2, 3, 1, 2]
        r2 = [0, 1, 2, 3, 2, 2]
        self.assertAlmostEqual(raw_agreement(r1, r2), 5.0 / 6.0)
        self.assertGreater(quadratic_weighted_kappa(r1, r2), 0.8)
        self.assertGreater(krippendorff_alpha_ordinal(r1, r2), 0.8)
        self.assertAlmostEqual(cohen_kappa(["a", "b", "a"], ["a", "b", "a"]), 1.0)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)

        blocks = [[0, 1], [2, 3], [4, 5]]
        pt, lo, hi = block_bootstrap_ci(
            blocks,
            lambda idx: spearman_rho([r1[i] for i in idx], [r2[i] for i in idx]),
            n_resamples=100,
            seed=7,
        )
        self.assertTrue(lo <= pt <= hi)


if __name__ == "__main__":
    unittest.main()
