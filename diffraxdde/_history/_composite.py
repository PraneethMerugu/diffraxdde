"""Composite history combining function and computed history."""

import jax
import jax.numpy as jnp
import equinox as eqx
from typing import Any
from jaxtyping import Array, Float

from .._typing import typechecked
from ._function import FunctionHistory
from ._dense import DenseHistory

__all__ = ["CompositeHistory"]


class CompositeHistory(eqx.Module):
    """
    Combines a user-provided initial history function with computed history.
    
    For DDEs, the history φ(t) for t < t0 is typically given analytically,
    while history for t >= t0 is computed during the solve. This class
    seamlessly handles both regions.
    
    Example:
        >>> initial = FunctionHistory(lambda t: jnp.array([1.0, 0.0]), state_dim=2)
        >>> computed = DenseHistory.create(capacity=100, state_dim=2)
        >>> history = CompositeHistory(initial, computed, t0=0.0)
        >>> 
        >>> history.evaluate(-1.0)  # Uses initial (function)
        >>> history.evaluate(0.5)   # Uses computed (dense)
    """
    initial_history: FunctionHistory
    computed_history: DenseHistory
    t0: Float[Array, ""]
    
    @typechecked
    def evaluate(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        """
        Evaluate history at time t, dispatching to appropriate source.
        
        Args:
            t: Query time
            
        Returns:
            State at time t from either initial or computed history
        """
        return jax.lax.cond(
            t < self.t0,
            lambda: self.initial_history.evaluate(t),
            lambda: self.computed_history.evaluate(t),
        )

    @typechecked
    def evaluate_derivative(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        """
        Evaluate history derivative at time t, dispatching to appropriate source.
        
        Args:
            t: Query time
            
        Returns:
            State derivative at time t
        """
        return jax.lax.cond(
            t < self.t0,
            lambda: self.initial_history.evaluate_derivative(t),
            lambda: self.computed_history.evaluate_derivative(t),
        )
    
    @typechecked
    def update(
        self,
        t0: Float[Array, ""],
        t1: Float[Array, ""],
        dense_info: dict[str, Any],
    ) -> "CompositeHistory":
        """
        Update the computed history portion.
        
        Args:
            t0: Step start time
            t1: Step end time
            dense_info: Dict from solver.step()
            
        Returns:
            New CompositeHistory with updated computed_history
        """
        new_computed = self.computed_history.update(t0, t1, dense_info)
        return eqx.tree_at(
            lambda h: h.computed_history,
            self,
            new_computed,
        )
