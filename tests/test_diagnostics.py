"""
Unit tests for Traffic1 Linear Algebra Diagnostics (core/diagnostics.py).
"""

import unittest
import numpy as np

from core.diagnostics import (
    analyze_condition_number,
    analyze_diagonal_dominance,
    analyze_physical_feasibility,
    analyze_rouche_capelli,
)


class TestDiagnostics(unittest.TestCase):
    """Verify all four diagnostic helpers across standard and edge-case matrices."""

    def test_rouche_capelli_classifications(self):
        # Unique solution
        a_u = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
        b_u = np.array([150.0, 130.0, 140.0])
        rc_u = analyze_rouche_capelli(a_u, b_u)
        self.assertEqual(rc_u.classification, "unique")
        self.assertEqual(rc_u.badge_tone, "sage")
        self.assertEqual(rc_u.rank_a, 3)
        self.assertEqual(rc_u.rank_ab, 3)

        # Infinitely many solutions
        a_inf = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        b_inf = np.array([100.0, 80.0])
        rc_inf = analyze_rouche_capelli(a_inf, b_inf)
        self.assertEqual(rc_inf.classification, "infinite")
        self.assertEqual(rc_inf.badge_tone, "peach")
        self.assertEqual(rc_inf.free_variables, 1)

        # Inconsistent
        a_inc = np.array([[1.0, 1.0], [1.0, 1.0]])
        b_inc = np.array([100.0, 150.0])
        rc_inc = analyze_rouche_capelli(a_inc, b_inc)
        self.assertEqual(rc_inc.classification, "inconsistent")
        self.assertEqual(rc_inc.badge_tone, "terracotta")

    def test_condition_number_stability_levels(self):
        # Well-conditioned
        c_well = analyze_condition_number(np.eye(3))
        self.assertFalse(c_well.is_infinite)
        self.assertEqual(c_well.tone, "sage")

        # Moderately conditioned (100 <= cond <= 1e4)
        c_mod = analyze_condition_number(np.diag([1.0, 500.0]))
        self.assertFalse(c_mod.is_infinite)
        self.assertEqual(c_mod.tone, "peach")

        # Ill-conditioned (> 1e4)
        c_ill = analyze_condition_number(np.diag([1.0, 5e4]))
        self.assertFalse(c_ill.is_infinite)
        self.assertEqual(c_ill.tone, "terracotta")

        # Singular -> infinite
        c_sing = analyze_condition_number(np.array([[1.0, 2.0], [2.0, 4.0]]))
        self.assertTrue(c_sing.is_infinite)
        self.assertEqual(c_sing.tone, "terracotta")
        self.assertIn("∞", c_sing.formatted_value)

    def test_diagonal_dominance_cases(self):
        # Strict
        d_strict = analyze_diagonal_dominance(np.array([[4.0, -1.0], [-1.0, 4.0]]))
        self.assertTrue(d_strict.applicable)
        self.assertEqual(d_strict.category, "strict")
        self.assertEqual(d_strict.tone, "sage")

        # Weak
        d_weak = analyze_diagonal_dominance(np.array([[4.0, -1.0], [-2.0, 2.0]]))
        self.assertTrue(d_weak.applicable)
        self.assertEqual(d_weak.category, "weak")
        self.assertEqual(d_weak.tone, "peach")

        # Not diagonally dominant
        d_none = analyze_diagonal_dominance(np.array([[1.0, 5.0], [5.0, 1.0]]))
        self.assertTrue(d_none.applicable)
        self.assertEqual(d_none.category, "none")
        self.assertEqual(d_none.tone, "peach")

        # Non-square
        d_rect = analyze_diagonal_dominance(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        self.assertFalse(d_rect.applicable)
        self.assertEqual(d_rect.category, "non_square")

    def test_physical_feasibility_and_floating_point_noise(self):
        # -0.0 and -1e-16 must NOT trigger negative warning
        f_ok = analyze_physical_feasibility([80.0, -0.0, -1e-16], ["x1", "x2", "x3"])
        self.assertTrue(f_ok.is_feasible)
        self.assertEqual(len(f_ok.negative_entries), 0)

        # Real negative flow triggers warning
        f_neg = analyze_physical_feasibility([80.0, -25.0, 60.0], ["x1", "x2", "x3"])
        self.assertFalse(f_neg.is_feasible)
        self.assertEqual(f_neg.negative_entries, [("x2", -25.0)])
        self.assertIn("x2 = -25", f_neg.summary_text)


if __name__ == "__main__":
    unittest.main()
