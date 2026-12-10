"""
Page 6: Project Information & Module 5 Educational Mode (Peach Atelier).
"""

import pandas as pd
import streamlit as st

from components.ui_components import render_divider, render_info_card, render_page_hero


def render() -> None:
    """Render the Project Information & Module 5 Educational Guide page."""
    render_page_hero(
        eyebrow="ACADEMIC DOCUMENTATION · LINEAR ALGEBRA ESSENTIALS",
        title="Traffic1 — Project Information & Module 5 Guide",
        subtitle=(
            "College-level academic project demonstrating Module 5: Systems of Linear "
            "Equations through simulated traffic-flow conservation, matrix modelling, "
            "and five numerical solvers."
        ),
    )

    col_meta1, col_meta2, col_meta3 = st.columns(3, gap="medium")
    with col_meta1:
        render_info_card("Academic Subject", "Linear Algebra Essentials", min_height=110)
    with col_meta2:
        render_info_card("Curriculum Module", "Module 5 — Systems of Linear Equations", min_height=110)
    with col_meta3:
        render_info_card("Project Scope", "Educational Traffic-Flow Simulation (No Live CCTV / GPS)", min_height=110)

    render_divider()

    # Educational Mode Tabs
    tab_realworld, tab_concepts, tab_algos, tab_stack = st.tabs(
        ["Real-World Traffic Usefulness", "Module 5 Core Concepts", "Five Numerical Algorithms", "Objectives & Tech Stack"]
    )

    with tab_realworld:
        st.subheader("How Traffic1 Applies to Real-World Traffic Engineering")
        rw1, rw2 = st.columns(2, gap="medium")
        with rw1:
            render_info_card(
                "1. Estimating Unmonitored Streets (Sensor Cost Reduction)",
                "Installing inductive loops or cameras on every city street is expensive. Measuring key entry/exit points lets engineers calculate unknown internal street volumes via conservation at intersections.",
                min_height=145,
            )
            render_info_card(
                "2. Detecting Faulty or Broken Counters",
                "If a road sensor malfunctions or drifts, incoming and outgoing sums contradict each other (rank(A) < rank([A|B])). Traffic1 detects this inconsistency instead of returning wrong estimates.",
                min_height=145,
            )
        with rw2:
            render_info_card(
                "3. Planning Signal Timing & Highway Ramps",
                "Knowing hourly volume on unmonitored exit ramps and side streets helps planners tune traffic light green phases and identify congested corridors.",
                min_height=145,
            )
            render_info_card(
                "4. Identifying Missing Sensor Locations",
                "When a network yields Infinitely Many Solutions (e.g., Metro-4 Closed Grid), Linear Algebra reveals exactly how many additional road counters are needed to make flows uniquely observable.",
                min_height=145,
            )

    with tab_concepts:
        st.subheader("Module 5 Mathematical Concepts")
        c1, c2 = st.columns(2)
        with c1:
            render_info_card(
                "Systems of Linear Equations & Matrix Form AX = B",
                (
                    "A system of <em>m</em> linear equations in <em>n</em> unknowns is written compactly as "
                    "<strong>AX = B</strong>, where <strong>A</strong> is the m × n coefficient matrix, "
                    "<strong>X</strong> is the unknown flow vector, and <strong>B</strong> is the known "
                    "measurement vector.<br/><em>Example:</em> x + y = 150, y + z = 130, x + z = 140."
                ),
            )
            render_info_card(
                "Homogeneous vs. Non-Homogeneous Systems",
                (
                    "• <strong>Homogeneous (AX = 0):</strong> Always consistent; admits the trivial solution "
                    "X = 0, and non-trivial solutions if rank(A) &lt; n.<br/>"
                    "• <strong>Non-Homogeneous (AX = B, B ≠ 0):</strong> Represents networks with external "
                    "inflows/outflows or sensor readings."
                ),
            )
            render_info_card(
                "Matrix Rank & Solution Classification",
                (
                    "By the Rouché–Capelli theorem:<br/>"
                    "• <strong>rank(A) &lt; rank([A | B])</strong> → Inconsistent (no solution).<br/>"
                    "• <strong>rank(A) = rank([A | B]) = n</strong> → Unique solution.<br/>"
                    "• <strong>rank(A) = rank([A | B]) &lt; n</strong> → Infinitely many solutions (n − rank free variables)."
                ),
            )
        with c2:
            render_info_card(
                "Direct vs. Iterative Numerical Methods",
                (
                    "• <strong>Direct Methods</strong> (Gaussian, Gauss-Jordan, LU) compute the exact "
                    "solution up to floating-point rounding in a finite number of steps.<br/>"
                    "• <strong>Iterative Methods</strong> (Jacobi, Gauss-Seidel) refine an initial guess "
                    "X^(0) across sweeps k = 1, 2, ... until the step error falls below tolerance ε."
                ),
            )
            render_info_card(
                "Residual & Numerical Accuracy",
                (
                    "Given a candidate solution X, the <strong>residual vector</strong> is "
                    "<strong>r = AX − B</strong>. A smaller Euclidean residual norm ||AX − B||₂ "
                    "indicates closer satisfaction of the linear equations. Residual accuracy measures "
                    "equation fit, whereas convergence measures whether iterative sweeps stabilize."
                ),
            )
            render_info_card(
                "Educational Disclaimer",
                (
                    "Traffic1 uses predefined educational datasets and flow-conservation equations "
                    "(Incoming Flow = Outgoing Flow). It does not connect to live traffic cameras, "
                    "GPS probes, or real-time municipal control systems."
                ),
            )

    with tab_algos:
        st.subheader("Algorithm-by-Algorithm Breakdown")
        algo_guides = [
            (
                "1. Gaussian Elimination",
                "Transforms [A | B] into upper-triangular form [U | B'] and solves for X via back-substitution.",
                "Elementary row operations with partial pivoting (swapping the largest-magnitude column entry to the pivot) prevent division by small numbers.",
                "Eliminates coupled corridor unknowns one intersection equation at a time until the last road flow is isolated.",
                "Reliable for general non-singular square systems; O(n³). Requires re-running elimination if vector B changes.",
            ),
            (
                "2. Gauss-Jordan Elimination",
                "Reduces [A | B] completely to Reduced Row Echelon Form (RREF).",
                "Normalizes every pivot to 1 and eliminates entries both below and above each pivot column.",
                "Works on both square and rectangular traffic networks, directly revealing free variables or conflicting sensor rows.",
                "Immediately classifies unique, infinite, and inconsistent systems; slightly more arithmetic (~50% more operations) than Gaussian elimination.",
            ),
            (
                "3. LU Decomposition (PA = LU)",
                "Factors A (with row permutation P) into unit lower-triangular L and upper-triangular U, then solves LY = PB and UX = Y.",
                "Stores elimination multipliers inside L so A is factored once into triangular systems.",
                "Ideal when network topology A is fixed across multiple time-of-day measurement vectors B.",
                "Fast O(n²) solves for new RHS vectors B after initial O(n³) factorization; requires square non-singular A.",
            ),
            (
                "4. Jacobi Iterative Method",
                "Computes X^(k+1) simultaneously from X^(k) using x_i^(k+1) = (b_i − Σ_{j≠i} a_ij x_j^(k)) / a_ii.",
                "Splits A = D + (L + U) and iterates X^(k+1) = D⁻¹(B − (L + U)X^(k)).",
                "Models decentralized relaxation where each corridor updates its estimate from neighboring corridor values of the previous step.",
                "Easy to parallelize; however, requires non-zero diagonal entries and diverges if spectral radius ρ(T_J) ≥ 1.",
            ),
            (
                "5. Gauss-Seidel Iterative Method",
                "Updates each x_i^(k+1) sequentially in-place, immediately using newly computed values x_1^(k+1), ..., x_{i-1}^(k+1).",
                "Splits A = (D + L) + U and iterates X^(k+1) = (D + L)⁻¹(B − U X^(k)).",
                "Propagates updated flow estimates immediately around connected intersections within the same sweep.",
                "Typically converges faster than Jacobi on diagonally dominant systems; sequential updates are harder to parallelize and still require ρ(T_GS) < 1.",
            ),
        ]
        for title, what, idea, app_note, pros_cons in algo_guides:
            render_info_card(
                title,
                (
                    f"<strong>What it does:</strong> {what}<br/>"
                    f"<strong>Mathematical idea:</strong> {idea}<br/>"
                    f"<strong>Traffic-flow application:</strong> {app_note}<br/>"
                    f"<strong>Advantages &amp; limitations:</strong> {pros_cons}"
                ),
            )

    with tab_stack:
        st.subheader("Project Objectives & Technology Stack")
        render_info_card(
            "Academic & Engineering Objectives",
            (
                "• Model directed urban intersections using flow conservation (Incoming = Outgoing).<br/>"
                "• Formulate road network constraints systematically in matrix form AX = B.<br/>"
                "• Implement five Module 5 numerical solvers from first principles with step-by-step traces.<br/>"
                "• Compare direct and iterative solvers on accuracy, residuals, iterations, and convergence."
            ),
        )
        stack_df = pd.DataFrame(
            [
                {"Layer": "Programming Language", "Technology": "Python 3", "Role": "Core modelling, validation, and solver algorithms"},
                {"Layer": "Web Framework", "Technology": "Streamlit", "Role": "Interactive multi-page Peach Atelier analytics UI"},
                {"Layer": "Numerical Computing", "Technology": "NumPy", "Role": "Matrix storage, rank computation, and independent test verification"},
                {"Layer": "Tabular Data", "Technology": "Pandas", "Role": "Structured matrices, iteration tables, and CSV exports"},
                {"Layer": "Visualization", "Technology": "Plotly", "Role": "Directed traffic network graphs and analytics charts"},
            ]
        )
        st.dataframe(stack_df, width="stretch", hide_index=True)
