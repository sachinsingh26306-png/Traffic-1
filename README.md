# Traffic1 — Smart Traffic Flow Estimation Using Systems of Linear Equations

**Tagline:** *Smart Traffic Flow Estimation Through Linear Algebra.*

> **Academic Disclaimer:** Traffic1 is an educational traffic-flow estimation platform built on simulated road networks and systems of linear equations (**Linear Algebra Essentials — Module 5**). It is **not** a real-time traffic monitoring, CCTV, GPS, or traffic-control platform.

---

## Abstract

Traffic1 is an interactive Python and Streamlit analytics application that models directed urban road networks using flow conservation ($\text{Incoming Flow} = \text{Outgoing Flow}$) and solves the resulting linear systems $AX = B$ using five custom-implemented numerical algorithms: Gaussian Elimination, Gauss-Jordan Elimination, LU Decomposition, Jacobi, and Gauss-Seidel.

---

## Key Features

- **Interactive Traffic Network Simulator:** Directed Plotly road networks showing intersections, road IDs, known measurements, unknown variables, and solved flow overlays.
- **Matrix Modelling ($AX = B$):** Symbolic LaTeX formatting, matrix role tables, custom matrix/vector input with dimension and rank validation.
- **Five Custom Numerical Solvers:** Step-by-step row operations, $PA = LU$ factorization, iteration history tables, and residual verification ($r = AX - B$).
- **Advanced Analytics & Comparison:** Execution time comparison, grouped solution comparison, residual norm analysis, and iterative convergence plots.
- **Six Validated Scenarios & Export:** Module 5 edge-case scenarios plus downloadable Markdown (`.md`) and CSV (`.csv`) reports.

---

## 1. Project Introduction & Problem Statement

Urban road networks consist of interconnected intersections and directional road segments. Placing physical traffic counters on every single road segment is costly; instead, engineers measure traffic volumes at selected boundary points and estimate unknown internal corridor flows using **flow conservation** and **systems of linear equations**.

Traffic1 demonstrates how a physical road network translates into $AX = B$, how systems are classified by matrix rank, and how five classical direct and iterative numerical solvers compute and verify unknown traffic volumes.

---

## 2. Project Objectives

- Model directed urban intersections using flow conservation ($\text{Incoming Flow} = \text{Outgoing Flow}$).
- Formulate road constraints cleanly in matrix form $AX = B$ with full dimension and rank validation.
- Implement five Module 5 numerical algorithms from first principles with step-by-step algebraic working.
- Compare direct and iterative solvers on solution accuracy, residual norms, iteration counts, and convergence behaviour.
- Provide downloadable Markdown (`.md`) and CSV (`.csv`) reports matching the live computed results.

---

## 3. Mathematical Foundation & Module 5 Syllabus Mapping

Given coefficient matrix $A \in \mathbb{R}^{m \times n}$, unknown traffic flow vector $X \in \mathbb{R}^n$, and known measurement vector $B \in \mathbb{R}^m$:

$$AX = B$$

| Module 5 Syllabus Topic | Traffic1 Implementation |
| --- | --- |
| Homogeneous ($AX = 0$) & Non-Homogeneous ($AX = B$) Systems | `core/validation.py` classification & Scenario 2 (`AX = 0`) |
| Matrix Representation $[A \mid B]$ | `core/matrix_builder.py`, `components/matrix_display.py` |
| Gaussian Elimination | `algorithms/gaussian_elimination.py` (partial pivoting + back-substitution) |
| Gauss-Jordan Elimination | `algorithms/gauss_jordan.py` (RREF + rank/consistency detection) |
| LU Decomposition | `algorithms/lu_decomposition.py` ($PA = LU$, forward & backward substitution) |
| Jacobi Iterative Method | `algorithms/jacobi.py` (simultaneous updates, tolerance, divergence detection) |
| Gauss-Seidel Iterative Method | `algorithms/gauss_seidel.py` (sequential updates, convergence diagnostics) |
| Direct vs. Iterative Comparison | `pages/performance.py`, `algorithms/solver_engine.py` |

---

## 4. How Traffic Equations Are Constructed

At every internal intersection $I_k$, vehicle conservation requires:

$$\sum \text{Incoming Flows} = \sum \text{Outgoing Flows}$$

Rearranging unknown corridor variables ($x_1, x_2, \dots, x_n$) to the left-hand side and known boundary sensor counts to the right-hand side yields one linear row of $AX = B$ per intersection.

---

## 5. Five Implemented Algorithms

1. **Gaussian Elimination** — Partial pivoting, row swaps, forward elimination to upper-triangular form, singular pivot detection, and back-substitution.
2. **Gauss-Jordan Elimination** — Partial pivoting and reduction of $[A \mid B]$ to Reduced Row Echelon Form (RREF), handling square and rectangular systems and identifying inconsistent or underdetermined systems.
3. **LU Decomposition** — Factors $PA = LU$ with partial pivoting, verifies $\|PA - LU\|_\infty$, and solves $LY = PB$ then $UX = Y$.
4. **Jacobi Iterative Method** — Computes $X^{(k+1)} = D^{-1}(B - (L + U)X^{(k)})$ simultaneously with iteration history and spectral-radius / diagonal-dominance diagnostics.
5. **Gauss-Seidel Iterative Method** — Updates each $x_i^{(k+1)}$ sequentially in-place using the latest values, recording iteration history and convergence/divergence diagnostics.

---

## 6. Sample Scenarios Included

Traffic1 includes six mathematically validated scenarios in `data/sample_data.py`:
1. **Unique Solution:** $x + y = 150,\; y + z = 130,\; x + z = 140 \implies x = 80, y = 70, z = 60$.
2. **Homogeneous System ($AX = 0$):** Closed-loop circulation with $\text{rank}(A) = 2 < 3$.
3. **Infinitely Many Solutions:** Metro-4 Urban Grid conservation system ($\text{rank} = 3 < 4$ unknowns).
4. **Inconsistent System:** Conflicting sensor equations ($x_1 + x_2 = 120$ and $x_1 + x_2 = 160$).
5. **Iterative Convergence:** Strictly diagonally dominant $3 \times 3$ corridor system.
6. **Iterative Non-Convergence:** Weak-diagonal $2 \times 2$ system where direct solvers succeed ($[10, 10]$) while Jacobi/Gauss-Seidel diverge.

---

## 7. System Architecture & Technology Stack

- **Stack:** Python 3, Streamlit, NumPy, Pandas, Plotly.
- **Design System:** **Traffic1 – Peach Atelier** (`#FFF9F3` ivory, `#FBF1E9` cream, `#FFFFFF` cards, `#C9785B` terracotta, `#829681` sage, `#49372F` dark typography).

```text
.
├── app.py                          # Streamlit entry point
├── requirements.txt                # Dependencies
├── README.md                       # Documentation
├── .streamlit/config.toml          # Light Peach Atelier theme config
├── algorithms/                     # 5 independent solvers + solver_engine.py
├── core/                           # Domain models, matrix builder, validation, state, exporter
├── components/                     # Sidebar, KPIs, Plotly network, matrix & solver UI
├── pages/                          # Overview, Network, Modelling, Solver, Performance, Information
├── data/                           # Predefined networks & 6 Module 5 scenarios
├── assets/styles.css               # Peach Atelier stylesheet
└── tests/test_algorithms.py        # Unit test suite
```

---

## 8. Installation, Execution & Testing

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   streamlit run app.py
   ```
   *(If `streamlit` is not on your Windows `PATH`, run `py -m streamlit run app.py`.)*
3. Run the automated test suite:
   ```bash
   py -m unittest discover -s tests -v
   ```

---

## 9. Limitations & Future Scope

- Uses simulated educational traffic networks and sensor counts rather than live traffic feeds.
- Closed conservation networks naturally yield underdetermined systems ($\text{rank}(A) < n$) unless internal road sensors are added.
- Jacobi and Gauss-Seidel are not guaranteed to converge on non-diagonally-dominant systems.
- Wall-clock execution times depend on matrix size and the local execution environment.
- **Future Scope:** Support for parameterized free-variable expressions in underdetermined systems, sparse matrix storage for large city grids, and least-squares estimation for noisy overdetermined sensor networks.
