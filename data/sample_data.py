"""
Predefined educational traffic networks, matrix presets, and 6 validated Module 5 scenarios.

All networks and matrix datasets are self-contained academic examples designed for
Linear Algebra (Module 5: Systems of Linear Equations). They do not represent
live CCTV, GPS, or real-time sensor streams.
"""

from dataclasses import dataclass
from typing import Dict
import numpy as np

from core.matrix_builder import LinearSystemModel, build_linear_system, build_network_conservation_system
from core.traffic_model import Intersection, RoadSegment, TrafficNetwork

DEFAULT_NETWORK_ID = "downtown_sector"


@dataclass(frozen=True)
class EducationalScenario:
    """Mathematically validated Module 5 scenario with traffic context and observation guide."""

    id: str
    name: str
    category: str
    traffic_context: str
    what_to_observe: str
    model: LinearSystemModel


def get_demo_networks() -> Dict[str, TrafficNetwork]:
    """Return dictionary of predefined educational road networks with spacious layouts."""

    # 1. Solvable 4x4 Real-World Style Sector (Default)
    downtown_sector = TrafficNetwork(
        id="downtown_sector",
        name="Downtown Arterial Sector",
        subtitle="Solvable 4-Intersection Urban Zone (6 Sensors → 4 Estimated Roads)",
        description=(
            "A 4-intersection downtown arterial sector with 6 active traffic sensors and "
            "4 unmonitored road links (x1–x4), forming a uniquely solvable 4×4 system."
        ),
        intersections=[
            Intersection("I1", "Main & 1st (I1)", 1.5, 3.0, is_external=False, description="Main St & 1st Ave"),
            Intersection("I2", "Main & 2nd (I2)", 4.5, 3.0, is_external=False, description="Main St & 2nd Ave"),
            Intersection("I3", "Oak & 1st (I3)", 1.5, 0.8, is_external=False, description="Oak St & 1st Ave"),
            Intersection("I4", "Oak & 2nd (I4)", 4.5, 0.8, is_external=False, description="Oak St & 2nd Ave"),
            Intersection("E_W1", "West Entry", -0.5, 3.0, is_external=True),
            Intersection("E_N2", "North Entry", 4.5, 4.6, is_external=True),
            Intersection("E_E2", "East Exit", 6.5, 3.0, is_external=True),
            Intersection("E_W3", "SW Entry", -0.5, 0.8, is_external=True),
            Intersection("E_S3", "South Exit", 1.5, -0.8, is_external=True),
            Intersection("E_HWY", "Hwy 4 Exit", 6.5, 0.8, is_external=True),
        ],
        road_segments=[
            RoadSegment("R1", "Main St Eastbound (I1 -> I2)", "I1", "I2", is_known=False, flow_variable="x1"),
            RoadSegment("R2", "2nd Ave Southbound (I2 -> I4)", "I2", "I4", is_known=False, flow_variable="x2"),
            RoadSegment("R3", "Oak St Eastbound (I3 -> I4)", "I3", "I4", is_known=False, flow_variable="x3"),
            RoadSegment("R4", "Highway 4 Exit Ramp (I4 -> Hwy)", "I4", "E_HWY", is_known=False, flow_variable="x4"),
            RoadSegment("M1", "West Approach -> I1", "E_W1", "I1", is_known=True, measured_flow=450.0),
            RoadSegment("M2", "1st Ave Counter (I1 -> I3)", "I1", "I3", is_known=True, measured_flow=200.0),
            RoadSegment("M3", "North Approach -> I2", "E_N2", "I2", is_known=True, measured_flow=160.0),
            RoadSegment("M4", "I2 -> East Exit", "I2", "E_E2", is_known=True, measured_flow=190.0),
            RoadSegment("M5", "SW Approach -> I3", "E_W3", "I3", is_known=True, measured_flow=180.0),
            RoadSegment("M6", "I3 -> South Exit", "I3", "E_S3", is_known=True, measured_flow=140.0),
        ],
    )

    # 2. Classic Underdetermined Closed 4-Corner Loop
    metro_4 = TrafficNetwork(
        id="metro_4_grid",
        name="Metro-4 Closed Grid",
        subtitle="Underdetermined 4-Intersection Block (Rank 3 < 4 Unknowns)",
        description=(
            "A classic 4-intersection closed block with only boundary counters. "
            "Demonstrates why closed loops have 1 free variable unless an internal sensor is added."
        ),
        intersections=[
            Intersection("I1", "Intersection I1 (NW)", 1.5, 3.0, is_external=False, description="North-West Junction"),
            Intersection("I2", "Intersection I2 (NE)", 4.5, 3.0, is_external=False, description="North-East Junction"),
            Intersection("I3", "Intersection I3 (SW)", 1.5, 0.8, is_external=False, description="South-West Junction"),
            Intersection("I4", "Intersection I4 (SE)", 4.5, 0.8, is_external=False, description="South-East Junction"),
            Intersection("E_W1", "West Entry", -0.5, 3.0, is_external=True),
            Intersection("E_N2", "North Entry", 4.5, 4.6, is_external=True),
            Intersection("E_E2", "East Exit", 6.5, 3.0, is_external=True),
            Intersection("E_W3", "SW Entry", -0.5, 0.8, is_external=True),
            Intersection("E_S3", "South Exit", 1.5, -0.8, is_external=True),
            Intersection("E_E4", "SE Exit", 6.5, 0.8, is_external=True),
        ],
        road_segments=[
            RoadSegment("R1", "North Avenue (I1 -> I2)", "I1", "I2", is_known=False, flow_variable="x1"),
            RoadSegment("R2", "East Boulevard (I2 -> I4)", "I2", "I4", is_known=False, flow_variable="x2"),
            RoadSegment("R3", "South Avenue (I3 -> I4)", "I3", "I4", is_known=False, flow_variable="x3"),
            RoadSegment("R4", "West Street (I1 -> I3)", "I1", "I3", is_known=False, flow_variable="x4"),
            RoadSegment("M1", "West Approach -> I1", "E_W1", "I1", is_known=True, measured_flow=320.0),
            RoadSegment("M2", "North Approach -> I2", "E_N2", "I2", is_known=True, measured_flow=140.0),
            RoadSegment("M3", "I2 -> East Exit", "I2", "E_E2", is_known=True, measured_flow=210.0),
            RoadSegment("M4", "SW Approach -> I3", "E_W3", "I3", is_known=True, measured_flow=180.0),
            RoadSegment("M5", "I3 -> South Exit", "I3", "E_S3", is_known=True, measured_flow=160.0),
            RoadSegment("M6", "I4 -> SE Exit", "I4", "E_E4", is_known=True, measured_flow=270.0),
        ],
    )

    triangular_loop = TrafficNetwork(
        id="triangular_loop",
        name="Triangular Arterial Loop",
        subtitle="3-Intersection One-Way Ring (Educational Loop)",
        description=(
            "A compact 3-junction one-way traffic loop demonstrating circular flow "
            "conservation with 3 unknown internal arcs and 4 boundary measurements."
        ),
        intersections=[
            Intersection("I1", "Intersection I1 (North)", 3.0, 3.6, is_external=False, description="North Hub"),
            Intersection("I2", "Intersection I2 (SW)", 1.2, 0.8, is_external=False, description="South-West Hub"),
            Intersection("I3", "Intersection I3 (SE)", 4.8, 0.8, is_external=False, description="South-East Hub"),
            Intersection("E_N", "North Entry", 3.0, 5.2, is_external=True),
            Intersection("E_SW", "SW Exit", -0.6, 0.2, is_external=True),
            Intersection("E_SE_IN", "East Entry", 6.6, 1.8, is_external=True),
            Intersection("E_SE_OUT", "SE Exit", 6.6, -0.2, is_external=True),
        ],
        road_segments=[
            RoadSegment("R1", "NW Link (I1 -> I2)", "I1", "I2", is_known=False, flow_variable="x1"),
            RoadSegment("R2", "South Link (I2 -> I3)", "I2", "I3", is_known=False, flow_variable="x2"),
            RoadSegment("R3", "NE Link (I3 -> I1)", "I3", "I1", is_known=False, flow_variable="x3"),
            RoadSegment("M1", "North Entry -> I1", "E_N", "I1", is_known=True, measured_flow=220.0),
            RoadSegment("M2", "I2 -> SW Exit", "I2", "E_SW", is_known=True, measured_flow=150.0),
            RoadSegment("M3", "East Entry -> I3", "E_SE_IN", "I3", is_known=True, measured_flow=90.0),
            RoadSegment("M4", "I3 -> SE Exit", "I3", "E_SE_OUT", is_known=True, measured_flow=160.0),
        ],
    )

    campus_corridor = TrafficNetwork(
        id="campus_corridor",
        name="Campus 5-Node Corridor",
        subtitle="5-Intersection Multi-Branch Network",
        description=(
            "A 5-intersection arterial corridor with split and merge branches, "
            "6 unknown internal flows (x1-x6), and 6 boundary measurements."
        ),
        intersections=[
            Intersection("I1", "West Gate (I1)", 0.5, 2.5, is_external=False),
            Intersection("I2", "North Plaza (I2)", 3.5, 4.3, is_external=False),
            Intersection("I3", "Central Hub (I3)", 6.2, 2.5, is_external=False),
            Intersection("I4", "South Lab (I4)", 3.5, 0.7, is_external=False),
            Intersection("I5", "East Gate (I5)", 9.0, 2.5, is_external=False),
            Intersection("E1", "West Entry", -1.8, 2.5, is_external=True),
            Intersection("E2", "North Entry", 1.8, 6.2, is_external=True),
            Intersection("E3", "NE Exit", 5.2, 6.2, is_external=True),
            Intersection("E4", "Central Exit", 6.8, 4.6, is_external=True),
            Intersection("E5", "South Entry", 3.5, -1.3, is_external=True),
            Intersection("E6", "East Exit", 11.3, 2.5, is_external=True),
        ],
        road_segments=[
            RoadSegment("R1", "NW Connector (I1 -> I2)", "I1", "I2", is_known=False, flow_variable="x1"),
            RoadSegment("R2", "SW Connector (I1 -> I4)", "I1", "I4", is_known=False, flow_variable="x2"),
            RoadSegment("R3", "Upper Ave (I2 -> I3)", "I2", "I3", is_known=False, flow_variable="x3"),
            RoadSegment("R4", "Cross Link (I4 -> I3)", "I4", "I3", is_known=False, flow_variable="x4"),
            RoadSegment("R5", "Main East (I3 -> I5)", "I3", "I5", is_known=False, flow_variable="x5"),
            RoadSegment("R6", "Lower East (I4 -> I5)", "I4", "I5", is_known=False, flow_variable="x6"),
            RoadSegment("M1", "West Entry -> I1", "E1", "I1", is_known=True, measured_flow=250.0),
            RoadSegment("M2", "North Entry -> I2", "E2", "I2", is_known=True, measured_flow=120.0),
            RoadSegment("M3", "I2 -> NE Exit", "I2", "E3", is_known=True, measured_flow=100.0),
            RoadSegment("M4", "I3 -> Central Exit", "I3", "E4", is_known=True, measured_flow=140.0),
            RoadSegment("M5", "South Entry -> I4", "E5", "I4", is_known=True, measured_flow=160.0),
            RoadSegment("M6", "I5 -> East Exit", "I5", "E6", is_known=True, measured_flow=290.0),
        ],
    )

    return {
        downtown_sector.id: downtown_sector,
        metro_4.id: metro_4,
        triangular_loop.id: triangular_loop,
        campus_corridor.id: campus_corridor,
    }


def get_network_by_id(network_id: str) -> TrafficNetwork:
    """Retrieve a predefined network by ID, falling back to the default demo network."""
    networks = get_demo_networks()
    return networks.get(network_id, networks[DEFAULT_NETWORK_ID])


def get_educational_matrix_model() -> LinearSystemModel:
    """
    Return the core Module 5 simplified educational measurement model:
        x + y = 150
        y + z = 130
        x + z = 140
    Expected unique solution: x = 80, y = 70, z = 60.
    """
    matrix_a = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    vector_b = np.array([150.0, 130.0, 140.0], dtype=float)
    return build_linear_system(
        matrix_a=matrix_a,
        vector_b=vector_b,
        variables=["x", "y", "z"],
        title="Simplified Educational Measurement Model (3x3 Unique System)",
        subtitle="Consistent non-homogeneous linear system with unique solution",
        source_label="Simplified Educational Measurement Model",
        equation_labels=["Measurement Eq 1", "Measurement Eq 2", "Measurement Eq 3"],
        notes=(
            "Clearly labeled as a simplified educational measurement model for Module 5 "
            "demonstration: x + y = 150, y + z = 130, x + z = 140."
        ),
        expected_reference_note="Reference analytical solution: x = 80, y = 70, z = 60.",
    )


def get_diagonally_dominant_preset() -> LinearSystemModel:
    """Return a 3x3 strictly diagonally dominant educational system."""
    matrix_a = np.array(
        [
            [4.0, -1.0, 0.0],
            [-1.0, 4.0, -1.0],
            [0.0, -1.0, 4.0],
        ],
        dtype=float,
    )
    vector_b = np.array([150.0, 200.0, 150.0], dtype=float)
    return build_linear_system(
        matrix_a=matrix_a,
        vector_b=vector_b,
        variables=["x1", "x2", "x3"],
        title="Diagonally Dominant Educational Model (3x3)",
        subtitle="Structured system illustrating strict diagonal dominance for iterative methods",
        source_label="Educational Iterative Convergence Preset",
        equation_labels=["Constraint 1", "Constraint 2", "Constraint 3"],
        notes=(
            "Educational 3x3 strictly diagonally dominant matrix preset designed to "
            "demonstrate Jacobi and Gauss-Seidel convergence."
        ),
    )


def get_educational_scenarios() -> Dict[str, EducationalScenario]:
    """Return all 6 mathematically validated Module 5 educational scenarios + Downtown Sector."""
    downtown_model = build_network_conservation_system(get_network_by_id("downtown_sector"))
    unique_model = get_educational_matrix_model()
    iter_conv_model = get_diagonally_dominant_preset()

    homogeneous_model = build_linear_system(
        matrix_a=np.array(
            [
                [1.0, -1.0, 0.0],
                [0.0, 1.0, -1.0],
                [-1.0, 0.0, 1.0],
            ],
            dtype=float,
        ),
        vector_b=np.array([0.0, 0.0, 0.0], dtype=float),
        variables=["x1", "x2", "x3"],
        title="Homogeneous Closed-Loop Circulation (AX = 0)",
        subtitle="Zero external inflows/outflows around a 3-node loop",
        source_label="Scenario: Homogeneous System (AX = 0)",
        equation_labels=["Node 1 Balance", "Node 2 Balance", "Node 3 Balance"],
        notes="Closed-loop traffic circulation with no external entry or exit.",
    )

    metro_4 = get_network_by_id("metro_4_grid")
    infinite_model = build_network_conservation_system(metro_4)

    inconsistent_model = build_linear_system(
        matrix_a=np.array(
            [
                [1.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=float,
        ),
        vector_b=np.array([120.0, 160.0], dtype=float),
        variables=["x1", "x2"],
        title="Conflicting Sensor Readings (Inconsistent System)",
        subtitle="Two sensors measuring the same merged corridor report contradictory totals",
        source_label="Scenario: Inconsistent System",
        equation_labels=["Upstream Sensor", "Downstream Sensor"],
        notes="rank(A) = 1 < rank([A|B]) = 2; demonstrates inconsistent system detection.",
    )

    non_conv_model = build_linear_system(
        matrix_a=np.array(
            [
                [1.0, 5.0],
                [5.0, 1.0],
            ],
            dtype=float,
        ),
        vector_b=np.array([60.0, 60.0], dtype=float),
        variables=["x1", "x2"],
        title="Non-Diagonally-Dominant Corridor (Divergent Iterative Case)",
        subtitle="Unique solution [10, 10] exists, but |a_ii| < sum |a_ij|",
        source_label="Scenario: Iterative Divergence Case",
        equation_labels=["Corridor Eq 1", "Corridor Eq 2"],
        notes="Direct solvers succeed (x1 = 10, x2 = 10), while Jacobi and Gauss-Seidel diverge.",
    )

    scenarios = [
        EducationalScenario(
            id="downtown_4x4",
            name="0. Downtown Arterial Sector (Real-World 4×4 Solvable Network)",
            category="Unique Solution · All 5 Solvers Succeed",
            traffic_context=(
                "City engineers place 6 counters on boundaries and 1st Ave, then estimate "
                "4 unmonitored roads (Main St, 2nd Ave, Oak St, Highway 4 Exit Ramp)."
            ),
            what_to_observe=(
                "Full rank (4 × 4, κ(A) ≈ 3.7). All 5 solvers compute exact hourly volumes: "
                "x1 = 250, x2 = 220, x3 = 240, x4 = 460 veh/hr."
            ),
            model=downtown_model,
        ),
        EducationalScenario(
            id="unique_measurement",
            name="1. Unique Solution (Simplified Measurement Model)",
            category="Unique Solution · Non-Homogeneous",
            traffic_context="Three paired road-segment count sums (x+y=150, y+z=130, x+z=140).",
            what_to_observe=(
                "Full rank (rank = 3). Direct methods (Gaussian, Gauss-Jordan, LU) recover "
                "x = 80, y = 70, z = 60 with ~0 residual."
            ),
            model=unique_model,
        ),
        EducationalScenario(
            id="homogeneous_loop",
            name="2. Homogeneous System (Closed-Loop Circulation AX = 0)",
            category="Homogeneous · Infinitely Many Solutions",
            traffic_context="Isolated 3-junction traffic roundabout with zero external entry or exit.",
            what_to_observe=(
                "B = 0 with rank(A) = 2 < 3 unknowns. Gauss-Jordan identifies the free variable "
                "(any constant loop flow x1 = x2 = x3 satisfies AX = 0)."
            ),
            model=homogeneous_model,
        ),
        EducationalScenario(
            id="infinite_metro4",
            name="3. Infinitely Many Solutions (Metro-4 Closed Grid)",
            category="Underdetermined · Flow Conservation",
            traffic_context="Metro-4 Urban Grid with 4 intersections, 4 internal unknowns, and 6 boundary sensors.",
            what_to_observe=(
                "Flow conservation yields 4 equations with rank = 3 < 4 unknowns (1 free variable). "
                "Shows why adding 1 internal sensor (like Downtown Sector) yields a unique solution."
            ),
            model=infinite_model,
        ),
        EducationalScenario(
            id="inconsistent_sensors",
            name="4. Inconsistent System (Faulty Sensor Detection)",
            category="Inconsistent · No Solution",
            traffic_context="Upstream sensor reads 120 veh/hr while downstream sensor on the same link reads 160 veh/hr.",
            what_to_observe=(
                "rank(A) = 1 < rank([A|B]) = 2. Proves a hardware fault or unmodeled side street; "
                "solvers flag INCONSISTENT instead of outputting wrong numbers."
            ),
            model=inconsistent_model,
        ),
        EducationalScenario(
            id="iterative_convergent",
            name="5. Iterative Convergence (Diagonally Dominant 3×3)",
            category="Unique Solution · Strictly Diagonally Dominant",
            traffic_context="Coupled 3-corridor balance system where each diagonal coefficient dominates row off-diagonals.",
            what_to_observe=(
                "Both Jacobi and Gauss-Seidel converge smoothly; Gauss-Seidel requires fewer "
                "iterations due to sequential updates."
            ),
            model=iter_conv_model,
        ),
        EducationalScenario(
            id="iterative_divergent",
            name="6. Iterative Non-Convergence (Non-Diagonally Dominant)",
            category="Unique Solution · Iterative Divergence",
            traffic_context="2-corridor system with weak diagonal entries (1, 1) and strong off-diagonals (5, 5).",
            what_to_observe=(
                "Direct solvers find x1 = 10, x2 = 10 immediately, while Jacobi and Gauss-Seidel "
                "diverge because spectral radius ρ(T) > 1."
            ),
            model=non_conv_model,
        ),
    ]
    return {s.id: s for s in scenarios}
