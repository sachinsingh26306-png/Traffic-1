"""
Session state management and stale-result invalidation for Traffic1.
"""

import hashlib
from typing import Dict, Optional
import numpy as np
import streamlit as st

from core.matrix_builder import LinearSystemModel


def compute_model_signature(model: LinearSystemModel) -> str:
    """Compute a deterministic hash representing Matrix A, Vector B, and variable names."""
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(model.matrix_a, dtype=float).tobytes())
    hasher.update(np.ascontiguousarray(model.vector_b, dtype=float).tobytes())
    hasher.update(",".join(model.variables).encode("utf-8"))
    return hasher.hexdigest()


def clear_computed_results() -> None:
    """Clear solver, comparison, and estimated-flow results from session state."""
    for key in (
        "last_solver_result",
        "last_solver_vars",
        "last_comparison_results",
        "last_comparison_vars",
        "estimated_network_flows",
    ):
        st.session_state.pop(key, None)


def set_active_model(model: LinearSystemModel) -> None:
    """
    Set the active LinearSystemModel and automatically invalidate any stale
    solver or comparison results if the underlying matrix/vector changed.
    """
    new_sig = compute_model_signature(model)
    old_sig = st.session_state.get("active_model_signature")

    st.session_state["active_linear_model"] = model
    st.session_state["active_model_signature"] = new_sig

    if old_sig is not None and old_sig != new_sig:
        clear_computed_results()


def store_estimated_network_flows(
    variables: list[str],
    solution: Optional[list[float]],
) -> None:
    """Store solved flow values keyed by variable name for network visualization."""
    if solution is None or len(variables) != len(solution):
        st.session_state.pop("estimated_network_flows", None)
        return
    flows: Dict[str, float] = {var: float(val) for var, val in zip(variables, solution)}
    st.session_state["estimated_network_flows"] = flows

