"""
Comprehensive test suite for Traffic1 numerical algorithms, scenarios, and exports.
"""

import unittest
import numpy as np

from algorithms.gauss_jordan import solve_gauss_jordan
from algorithms.gauss_seidel import solve_gauss_seidel
from algorithms.gaussian_elimination import solve_gaussian_elimination
from algorithms.jacobi import solve_jacobi
from algorithms.lu_decomposition import solve_lu_decomposition
from algorithms.solver_engine import compare_algorithms
from core.exporter import build_comparison_csv, build_markdown_report, build_solution_csv
from core.matrix_builder import build_network_conservation_system
from core.state import compute_model_signature
from core.validation import parse_matrix_text, parse_vector_text, validate_linear_system
from data.sample_data import get_educational_scenarios, get_network_by_id


class TestTraffic1Algorithms(unittest.TestCase):
    """Test all five numerical solvers, scenarios, state signatures, and exports."""

    def test_unique_solution_educational_model(self):
        """Non-homogeneous 3x3 educational system with known unique solution [80, 70, 60]."""
        a = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
        b = np.array([150.0, 130.0, 140.0])
        expected = np.linalg.solve(a, b)

        for solver in (solve_gaussian_elimination, solve_gauss_jordan, solve_lu_decomposition):
            res = solver(a, b)
            self.assertTrue(res.success, f"{res.algorithm_name} failed: {res.message}")
            self.assertEqual(res.status, "SOLVED")
            self.assertEqual(res.classification.classification, "unique")
            np.testing.assert_allclose(res.solution, expected, atol=1e-9)
            self.assertLess(res.residual_norm, 1e-9)

    def test_lu_decomposition_factorization_identity(self):
        """Verify PA = LU numerically when partial pivoting is required."""
        a = np.array([[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]])
        b = np.array([-8.0, 0.0, 3.0])
        expected = np.linalg.solve(a, b)

        res = solve_lu_decomposition(a, b)
        self.assertTrue(res.success)
        np.testing.assert_allclose(res.solution, expected, atol=1e-9)
        self.assertIsNotNone(res.lu_factors)
        self.assertLess(res.lu_factors["factorization_error_inf"], 1e-12)

    def test_iterative_methods_converge_on_diagonally_dominant_system(self):
        """Strictly diagonally dominant 3x3 system: Jacobi & Gauss-Seidel must converge."""
        a = np.array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
        b = np.array([150.0, 200.0, 150.0])
        expected = np.linalg.solve(a, b)

        res_j = solve_jacobi(a, b, tol=1e-8, max_iterations=200)
        res_gs = solve_gauss_seidel(a, b, tol=1e-8, max_iterations=200)

        self.assertTrue(res_j.success)
        self.assertTrue(res_j.converged)
        np.testing.assert_allclose(res_j.solution, expected, atol=1e-6)

        self.assertTrue(res_gs.success)
        self.assertTrue(res_gs.converged)
        np.testing.assert_allclose(res_gs.solution, expected, atol=1e-6)
        self.assertLessEqual(res_gs.iterations, res_j.iterations)

    def test_homogeneous_system_unique_and_dependent(self):
        """Verify homogeneous systems (B = 0): full-rank -> X=0, singular -> infinite."""
        a_full = np.array([[3.0, 1.0], [1.0, 2.0]])
        b_zero = np.array([0.0, 0.0])
        res = solve_gaussian_elimination(a_full, b_zero)
        self.assertTrue(res.success)
        self.assertTrue(res.classification.is_homogeneous)
        np.testing.assert_allclose(res.solution, [0.0, 0.0], atol=1e-12)

        a_dep = np.array([[1.0, 2.0], [2.0, 4.0]])
        res_dep = solve_gauss_jordan(a_dep, b_zero)
        self.assertFalse(res_dep.success)
        self.assertEqual(res_dep.status, "INFINITE_SOLUTIONS")
        self.assertTrue(res_dep.classification.is_homogeneous)

    def test_singular_system(self):
        """Singular square matrix must be detected cleanly without fabricated solutions."""
        a = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]])
        b = np.array([6.0, 12.0, 3.0])

        for solver in (solve_gaussian_elimination, solve_gauss_jordan, solve_lu_decomposition, solve_jacobi, solve_gauss_seidel):
            res = solver(a, b)
            self.assertFalse(res.success)
            self.assertIn(res.status, ("INFINITE_SOLUTIONS", "SINGULAR"))
            self.assertIsNone(res.solution)

    def test_inconsistent_system(self):
        """Inconsistent system (rank(A) < rank([A|B])) must return INCONSISTENT."""
        a = np.array([[1.0, 1.0], [1.0, 1.0]])
        b = np.array([100.0, 150.0])

        for solver in (solve_gaussian_elimination, solve_gauss_jordan, solve_lu_decomposition, solve_jacobi, solve_gauss_seidel):
            res = solver(a, b)
            self.assertFalse(res.success)
            self.assertEqual(res.status, "INCONSISTENT")
            self.assertIsNone(res.solution)

    def test_underdetermined_system_and_network_conservation(self):
        """Underdetermined 2x3 system and Metro-4 network conservation system."""
        a = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        b = np.array([100.0, 80.0])

        res_gj = solve_gauss_jordan(a, b)
        self.assertFalse(res_gj.success)
        self.assertEqual(res_gj.status, "INFINITE_SOLUTIONS")

        res_g = solve_gaussian_elimination(a, b)
        self.assertFalse(res_g.success)
        self.assertEqual(res_g.status, "NOT_APPLICABLE")

        net = get_network_by_id("metro_4_grid")
        net_model = build_network_conservation_system(net)
        res_net = solve_gauss_jordan(net_model.matrix_a, net_model.vector_b)
        self.assertEqual(res_net.classification.classification, "infinite")

    def test_unsuitable_for_iterative_convergence(self):
        """Zero-diagonal and diverging non-diagonally-dominant systems."""
        a_zero_diag = np.array([[0.0, 1.0], [1.0, 1.0]])
        b_zd = np.array([70.0, 150.0])
        res_j_zd = solve_jacobi(a_zero_diag, b_zd)
        self.assertFalse(res_j_zd.success)
        self.assertEqual(res_j_zd.status, "NOT_APPLICABLE")

        a_div = np.array([[1.0, 5.0], [5.0, 1.0]])
        b_div = np.array([6.0, 6.0])
        res_j_div = solve_jacobi(a_div, b_div, initial_guess=np.array([0.0, 0.0]), tol=1e-6, max_iterations=50)
        self.assertFalse(res_j_div.success)
        self.assertFalse(res_j_div.converged)
        self.assertEqual(res_j_div.status, "DIVERGED")

    def test_all_educational_scenarios(self):
        """Verify all 7 Module 5 scenarios validate and behave as documented."""
        scenarios = get_educational_scenarios()
        self.assertEqual(len(scenarios), 7)

        # 0. Downtown 4x4 real-world solvable network (all 5 solvers succeed)
        dt_m = scenarios["downtown_4x4"].model
        for solver in (solve_gaussian_elimination, solve_gauss_jordan, solve_lu_decomposition, solve_jacobi, solve_gauss_seidel):
            r0 = solver(dt_m.matrix_a, dt_m.vector_b)
            self.assertTrue(r0.success, f"Downtown 4x4 failed for {r0.algorithm_name}: {r0.message}")
            np.testing.assert_allclose(r0.solution, [250.0, 220.0, 240.0, 460.0], atol=1e-5)

        # 1. Unique
        r1 = solve_gaussian_elimination(scenarios["unique_measurement"].model.matrix_a, scenarios["unique_measurement"].model.vector_b)
        self.assertTrue(r1.success)
        np.testing.assert_allclose(r1.solution, [80.0, 70.0, 60.0], atol=1e-9)

        # 2. Homogeneous
        r2 = solve_gauss_jordan(scenarios["homogeneous_loop"].model.matrix_a, scenarios["homogeneous_loop"].model.vector_b)
        self.assertEqual(r2.status, "INFINITE_SOLUTIONS")
        self.assertTrue(r2.classification.is_homogeneous)

        # 3. Infinitely many (Metro-4)
        r3 = solve_gauss_jordan(scenarios["infinite_metro4"].model.matrix_a, scenarios["infinite_metro4"].model.vector_b)
        self.assertEqual(r3.status, "INFINITE_SOLUTIONS")

        # 4. Inconsistent
        r4 = solve_gauss_jordan(scenarios["inconsistent_sensors"].model.matrix_a, scenarios["inconsistent_sensors"].model.vector_b)
        self.assertEqual(r4.status, "INCONSISTENT")

        # 5. Iterative convergent
        r5 = solve_gauss_seidel(scenarios["iterative_convergent"].model.matrix_a, scenarios["iterative_convergent"].model.vector_b, tol=1e-7)
        self.assertTrue(r5.success)
        self.assertTrue(r5.converged)

        # 6. Iterative divergent
        r6_dir = solve_gaussian_elimination(scenarios["iterative_divergent"].model.matrix_a, scenarios["iterative_divergent"].model.vector_b)
        self.assertTrue(r6_dir.success)
        np.testing.assert_allclose(r6_dir.solution, [10.0, 10.0], atol=1e-9)
        r6_iter = solve_jacobi(scenarios["iterative_divergent"].model.matrix_a, scenarios["iterative_divergent"].model.vector_b, max_iterations=40)
        self.assertEqual(r6_iter.status, "DIVERGED")

    def test_state_signatures_and_exports(self):
        """Verify model signature sensitivity and Markdown/CSV report generation."""
        scenarios = get_educational_scenarios()
        m1 = scenarios["unique_measurement"].model
        m2 = scenarios["iterative_convergent"].model
        self.assertNotEqual(compute_model_signature(m1), compute_model_signature(m2))

        cmp_res = compare_algorithms(None, m2.matrix_a, m2.vector_b, tol=1e-7, max_iterations=100)
        self.assertEqual(len(cmp_res), 5)

        md = build_markdown_report(m2, solver_result=cmp_res["gauss_seidel"], comparison_results=cmp_res)
        self.assertIn("Traffic1", md)
        self.assertIn("Gauss-Seidel", md)

        sol_csv = build_solution_csv(m2, cmp_res["gaussian"])
        self.assertIn("Gaussian Elimination", sol_csv)

        cmp_csv = build_comparison_csv(m2.variables, cmp_res)
        self.assertIn("Residual_L2", cmp_csv)

    def test_row_swapping_zero_first_pivot(self):
        """Matrix requiring partial pivoting (a_11 = 0) across all direct solvers."""
        a = np.array([[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]])
        b = np.array([-8.0, 0.0, 3.0])
        expected = np.linalg.solve(a, b)

        for solver in (solve_gaussian_elimination, solve_gauss_jordan, solve_lu_decomposition):
            res = solver(a, b)
            self.assertTrue(res.success, f"{res.algorithm_name} failed on zero-pivot swap")
            np.testing.assert_allclose(res.solution, expected, atol=1e-9)
            self.assertLess(res.residual_norm, 1e-9)

    def test_very_small_and_very_large_values(self):
        """Systems scaled by 1e-12 and 1e12 must classify and solve accurately."""
        for scale in (1e-12, 1e12):
            a = scale * np.array([[4.0, -1.0], [-1.0, 4.0]])
            b = scale * np.array([7.0, 11.0])
            expected = np.linalg.solve(a, b)

            for solver in (solve_gaussian_elimination, solve_gauss_jordan, solve_lu_decomposition, solve_jacobi, solve_gauss_seidel):
                res = solver(a, b)
                self.assertTrue(res.success, f"{res.algorithm_name} failed at scale {scale}: {res.message}")
                self.assertEqual(res.classification.classification, "unique")
                np.testing.assert_allclose(res.solution, expected, rtol=1e-5, atol=1e-8)

    def test_invalid_inputs(self):
        """Invalid text, missing, NaN, Inf, and oversized inputs must fail gracefully."""
        mat_bad, err_mat = parse_matrix_text("1 2\n3")
        self.assertIsNone(mat_bad)
        self.assertTrue(len(err_mat) > 0)

        mat_nan, err_nan = parse_matrix_text("1 nan\n0 1")
        self.assertIsNone(mat_nan)
        self.assertTrue(len(err_nan) > 0)

        vec_inf, err_inf = parse_vector_text("10 inf")
        self.assertIsNone(vec_inf)
        self.assertTrue(len(err_inf) > 0)

        vec_empty, err_empty = parse_vector_text("   ")
        self.assertIsNone(vec_empty)
        self.assertTrue(len(err_empty) > 0)

        val_mismatch = validate_linear_system(np.array([[1.0, 2.0]]), np.array([1.0, 2.0]))
        self.assertFalse(val_mismatch.is_valid)

        val_nan = validate_linear_system(np.array([[1.0, np.nan], [0.0, 1.0]]), np.array([1.0, 1.0]))
        self.assertFalse(val_nan.is_valid)

        val_big = validate_linear_system(np.eye(30), np.ones(30))
        self.assertFalse(val_big.is_valid)


if __name__ == "__main__":
    unittest.main()
