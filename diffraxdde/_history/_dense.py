"""Dense history using Diffrax's native interpolation."""

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import diffrax
from typing import Any, Optional
from jaxtyping import Array, Float, Int, PyTree

from .._typing import typechecked
from ._function import FunctionHistory

__all__ = ["DenseHistory", "CompositeHistory"]

# Solver stage counts for common Diffrax solvers
_SOLVER_STAGES = {
    'Euler': 1,
    'Heun': 2,
    'Midpoint': 2,
    'Ralston': 2,
    'Bosh3': 4,
    'Tsit5': 7,
    'Dopri5': 7,
    'Dopri8': 14,
}


# =============================================================================
# Helper Functions
# =============================================================================

def _interpolation_uses_k(interpolation_cls: Any) -> bool:
    """
    Determine if an interpolation class requires 'k' coefficients.
    
    Uses introspection on the class signature rather than brittle string matching.
    
    Args:
        interpolation_cls: The interpolation class (or bound method like from_k)
        
    Returns:
        True if the interpolation requires k coefficients, False otherwise
    """
    import inspect
    
    # Handle bound methods (like ThirdOrderHermitePolynomialInterpolation.from_k)
    if hasattr(interpolation_cls, '__self__'):
        # It's a bound method, check the underlying class
        return True  # from_k methods require k
    
    # Check init signature for 'k' parameter
    try:
        sig = inspect.signature(interpolation_cls.__init__)
        return 'k' in sig.parameters
    except (ValueError, TypeError):
        # Fallback: check class name
        name = getattr(interpolation_cls, '__name__', str(interpolation_cls))
        return 'Linear' not in name


# =============================================================================
# DenseHistory: Ring buffer with Diffrax interpolation
# =============================================================================

class DenseHistory(eqx.Module):
    """
    Ring buffer storing Diffrax dense output for history interpolation.
    
    Supports both flat array states and arbitrary PyTree structures (dicts, tuples,
    nested structures). PyTrees are automatically flattened for storage and
    unflattened on evaluation.
    
    Instead of storing (t, y, dy) and using custom Hermite interpolation,
    this class stores the full dense_info from solver.step() and uses
    Diffrax's native interpolation. This provides:
    
    - Higher-order interpolation (4th order for Tsit5 vs 3rd order Hermite)
    - Automatic autodiff through Diffrax's built-in JVP/VJP
    - PyTree support for complex state structures
    - Less custom code to maintain
    
    Storage Layout (internal, always flat):
        ts:     (capacity,)           - Step start times
        t_ends: (capacity,)           - Step end times
        y0s:    (capacity, state_dim) - Flattened state at step start
        y1s:    (capacity, state_dim) - Flattened state at step end
        ks:     (capacity, num_stages, state_dim) - Flattened RK stage coefficients
    
    Example:
        >>> # Flat array state
        >>> history = DenseHistory.create(capacity=100, y0=jnp.array([1.0, 2.0]))
        >>> 
        >>> # PyTree state (dict)
        >>> history = DenseHistory.create(capacity=100, y0={'pos': jnp.array([1.0]), 'vel': jnp.array([0.0])})
    """
    # Storage arrays (all static shapes for JAX compatibility)
    ts: Float[Array, "capacity"]
    t_ends: Float[Array, "capacity"]
    y0s: Float[Array, "capacity state_dim"]
    y1s: Float[Array, "capacity state_dim"]
    ks: Float[Array, "capacity num_stages state_dim"]
    
    # Ring buffer indices
    write_idx: Int[Array, ""]
    total_steps: Int[Array, ""]
    
    # Static configuration
    capacity: int = eqx.field(static=True)
    state_dim: int = eqx.field(static=True)  # Flattened dimension
    num_stages: int = eqx.field(static=True)
    interpolation_cls: Any = eqx.field(static=True)  # Solver's interpolation class
    uses_k: bool = eqx.field(static=True)  # Whether interpolation uses k coefficients
    treedef: Any = eqx.field(static=True, default=None)  # PyTree structure (None for flat arrays)
    leaf_shapes: tuple[tuple[int, ...], ...] | None = eqx.field(static=True, default=None)  # Shapes of PyTree leaves
    leaf_sizes: tuple[int, ...] | None = eqx.field(static=True, default=None)  # Sizes (products) of each leaf shape
    
    @classmethod
    def create(
        cls,
        capacity: int,
        y0: PyTree[Array] = None,
        state_dim: int = None,
        solver: diffrax.AbstractSolver = None,
        num_stages: int = None,
    ) -> "DenseHistory":
        """
        Factory method to create an empty DenseHistory buffer.
        
        Args:
            capacity: Maximum number of steps to store
            y0: Sample state for automatic dimension and PyTree structure inference.
                Can be a flat array or any PyTree structure (dict, tuple, etc.).
                Either y0 or state_dim must be provided.
            state_dim: Dimension of the flattened state vector (for backward compatibility).
                If both y0 and state_dim are provided, y0 takes precedence.
            solver: Diffrax solver to extract interpolation class from.
                    If None, defaults to Tsit5.
            num_stages: Number of RK stages. If None, inferred from solver.
            
        Returns:
            Empty DenseHistory ready for updates
            
        Example:
            >>> # With sample state (recommended)
            >>> history = DenseHistory.create(capacity=100, y0={'pos': jnp.array([1.0]), 'vel': jnp.array([0.0])})
            >>> 
            >>> # Legacy flat array API
            >>> history = DenseHistory.create(capacity=100, state_dim=2)
        """
        # Validate inputs before creating arrays
        if capacity is not None and capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        
        # Infer state_dim and treedef from y0 if provided
        treedef = None
        leaf_shapes = None
        if y0 is not None:
            flat_leaves, treedef = jax.tree.flatten(y0)
            # Convert to pure Python tuples of ints for JAX hashability
            leaf_shapes = tuple(tuple(int(s) for s in leaf.shape) for leaf in flat_leaves)
            # Precompute sizes to avoid int() on traced arrays later
            import numpy as np
            leaf_sizes = tuple(int(np.prod(shape)) for shape in leaf_shapes)
            state_dim = sum(leaf.size for leaf in flat_leaves)
        elif state_dim is None:
            raise ValueError("Either y0 or state_dim must be provided")
        
        # Validate state_dim
        if state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {state_dim}")
        
        # Default to Tsit5 if no solver provided
        if solver is None:
            solver = diffrax.Tsit5()
        
        # Get interpolation class from solver
        interpolation_cls = solver.interpolation_cls
        
        # Infer num_stages from solver if not provided
        if num_stages is None:
            solver_name = type(solver).__name__
            num_stages = _SOLVER_STAGES.get(solver_name, 7)
        
        # Determine if interpolation uses k coefficients
        # Check by inspecting the interpolation class signature
        uses_k = _interpolation_uses_k(interpolation_cls)
        
        return cls(
            ts=jnp.full(capacity, -jnp.inf),  # -inf marks empty slots
            t_ends=jnp.full(capacity, -jnp.inf),
            y0s=jnp.zeros((capacity, state_dim)),
            y1s=jnp.zeros((capacity, state_dim)),
            ks=jnp.zeros((capacity, num_stages, state_dim)),
            write_idx=jnp.array(0),
            total_steps=jnp.array(0),
            capacity=capacity,
            state_dim=state_dim,
            num_stages=num_stages,
            interpolation_cls=interpolation_cls,
            uses_k=uses_k,
            treedef=treedef,
            leaf_shapes=leaf_shapes,
            leaf_sizes=leaf_sizes if treedef is not None else None,
        )
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity}")
        if self.state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {self.state_dim}")
        if self.num_stages <= 0:
            raise ValueError(f"num_stages must be positive, got {self.num_stages}")
    
    @classmethod
    def from_solver_step(
        cls,
        capacity: int,
        dense_info: dict[str, Any],
        solver: diffrax.AbstractSolver,
    ) -> "DenseHistory":
        """
        Create DenseHistory by introspecting an actual solver step.
        
        This is more robust than `create()` as it auto-detects dimensions
        from the actual dense_info structure.
        
        Args:
            capacity: Maximum number of steps to store
            dense_info: Dict from a solver.step() call
            solver: The solver that produced the dense_info
            
        Returns:
            Empty DenseHistory with correct dimensions for this solver
            
        Example:
            >>> _, _, dense_info, _, _ = solver.step(...)
            >>> history = DenseHistory.from_solver_step(100, dense_info, solver)
        """
        y0 = dense_info['y0']
        state_dim = y0.reshape(-1).shape[0]
        
        if 'k' in dense_info:
            k = dense_info['k']
            num_stages = k.shape[0]
        else:
            num_stages = 1
        
        interpolation_cls = solver.interpolation_cls
        uses_k = 'k' in dense_info
        
        return cls(
            ts=jnp.full(capacity, -jnp.inf),
            t_ends=jnp.full(capacity, -jnp.inf),
            y0s=jnp.zeros((capacity, state_dim)),
            y1s=jnp.zeros((capacity, state_dim)),
            ks=jnp.zeros((capacity, num_stages, state_dim)),
            write_idx=jnp.array(0),
            total_steps=jnp.array(0),
            capacity=capacity,
            state_dim=state_dim,
            num_stages=num_stages,
            interpolation_cls=interpolation_cls,
            uses_k=uses_k,
        )
    
    @eqx.filter_jit
    @typechecked
    def update(
        self,
        t0: Float[Array, ""],
        t1: Float[Array, ""],
        dense_info: dict[str, Any],
    ) -> "DenseHistory":
        """
        Store a step's interpolation data in the ring buffer.
        
        PyTree inputs are automatically flattened for storage.
        
        Args:
            t0: Step start time
            t1: Step end time
            dense_info: Dict from solver.step() containing {'y0', 'y1'} and optionally 'k'.
                       Values can be PyTrees (will be flattened) or flat arrays.
            
        Returns:
            New DenseHistory with the step added
        """
        # Extract and flatten state values
        y0_raw = dense_info['y0']
        y1_raw = dense_info['y1']
        
        # Flatten based on treedef if present
        if self.treedef is not None:
            y0_leaves, _ = jax.tree.flatten(y0_raw)
            y1_leaves, _ = jax.tree.flatten(y1_raw)
            y0 = jnp.concatenate([leaf.reshape(-1) for leaf in y0_leaves])
            y1 = jnp.concatenate([leaf.reshape(-1) for leaf in y1_leaves])
        else:
            # Flat array case
            y0 = jnp.atleast_1d(y0_raw).reshape(-1)
            y1 = jnp.atleast_1d(y1_raw).reshape(-1)
        
        # Handle k: may not exist for simple solvers like Euler
        if 'k' in dense_info:
            k_raw = dense_info['k']
            
            if self.treedef is not None:
                # k is PyTree of shape (num_stages, *pytree_structure)
                # Need to flatten each stage
                # Actually, k from diffrax should already be structured appropriately
                # Let's check the structure: k should be (num_stages,) pytree
                # We need to flatten to (num_stages, state_dim)
                k_leaves, _ = jax.tree.flatten(k_raw)
                # k_leaves should be list of arrays, each of shape (num_stages, ...)
                # We need to transpose and flatten
                k = jnp.concatenate([leaf.reshape(leaf.shape[0], -1) for leaf in k_leaves], axis=1)
            else:
                k = k_raw
                if k.ndim == 1:
                    # Scalar state: k is (num_stages,) -> reshape to (num_stages, 1)
                    k = k[:, None]
            
            # Pad k to num_stages if solver uses fewer stages
            actual_stages = k.shape[0]
            if actual_stages < self.num_stages:
                padding = jnp.zeros((self.num_stages - actual_stages, self.state_dim))
                k = jnp.concatenate([k, padding], axis=0)
            elif actual_stages > self.num_stages:
                k = k[:self.num_stages]
        else:
            # For solvers without k (e.g., Euler), use zeros
            k = jnp.zeros((self.num_stages, self.state_dim))
        
        # Write to ring buffer
        idx = self.write_idx
        new_ts = self.ts.at[idx].set(t0)
        new_t_ends = self.t_ends.at[idx].set(t1)
        new_y0s = self.y0s.at[idx].set(y0)
        new_y1s = self.y1s.at[idx].set(y1)
        new_ks = self.ks.at[idx].set(k)
        
        new_write_idx = (self.write_idx + 1) % self.capacity
        new_total_steps = self.total_steps + 1
        
        return eqx.tree_at(
            lambda h: (h.ts, h.t_ends, h.y0s, h.y1s, h.ks, h.write_idx, h.total_steps),
            self,
            (new_ts, new_t_ends, new_y0s, new_y1s, new_ks, new_write_idx, new_total_steps),
        )
    
    def _find_segment(self, t: Float[Array, ""]) -> Int[Array, ""]:
        """
        Find the segment index containing time t.
        
        Uses the same circular buffer search logic as RingHistory.
        """
        is_full = self.total_steps >= self.capacity
        start_idx = jnp.where(is_full, self.write_idx, 0)
        count = jnp.minimum(self.total_steps, self.capacity)
        
        # Roll times to get logical ordering
        shifted_ts = jnp.roll(self.ts, -start_idx)
        search_ts = jnp.where(shifted_ts == -jnp.inf, jnp.inf, shifted_ts)
        
        # Binary search for segment
        logical_idx = jnp.searchsorted(search_ts, t, side="right") - 1
        logical_idx = jnp.clip(logical_idx, 0, jnp.maximum(0, count - 1))
        
        # Map back to physical index
        physical_idx = (logical_idx + start_idx) % self.capacity
        return physical_idx.astype(jnp.int32)
    
    @typechecked
    def evaluate(self, t: Float[Array, ""], check_bounds: bool = False) -> PyTree[Array]:
        """
        Query history at time t using the solver's native interpolation.
        
        Returns a PyTree matching the original structure if created with y0,
        otherwise returns a flat array.
        
        Uses the interpolation class from the solver for optimal accuracy:
        - Euler: Linear (1st order)
        - Heun: Cubic Hermite (3rd order)
        - Tsit5/Dopri5: 4th order polynomial
        - Dopri8: Higher order
        
        Args:
            t: Query time (must be within stored history range)
            check_bounds: If True, raises error when t is outside valid range.
                         Default False for performance.
            
        Returns:
            Interpolated state at time t (PyTree if treedef present, else flat array)
            
        Raises:
            jax.experimental.checkify.Error: If check_bounds=True and t is
                outside [t_min, t_max].
        """
        # Optional bounds validation (disabled by default for performance)
        if check_bounds:
            from jax.experimental import checkify
            checkify.check(
                t >= self.t_min,
                "Query time {t} is before buffer start {t_min}",
                t=t, t_min=self.t_min
            )
            checkify.check(
                t <= self.t_max,
                "Query time {t} is after buffer end {t_max}",
                t=t, t_max=self.t_max
            )
        
        idx = self._find_segment(t)
        
        # Extract segment data
        t0 = self.ts[idx]
        t1 = self.t_ends[idx]
        y0 = self.y0s[idx]
        y1 = self.y1s[idx]
        k = self.ks[idx]  # Shape: (num_stages, state_dim)
        
        # Use the solver's interpolation class
        # Build dense_info based on what the interpolation class expects
        if self.uses_k:
            dense_info = {'y0': y0, 'y1': y1, 'k': k}
        else:
            # For linear interpolation (Euler), only pass y0/y1
            dense_info = {'y0': y0, 'y1': y1}
        
        interp = self.interpolation_cls(t0=t0, t1=t1, **dense_info)
        
        result_flat = interp.evaluate(t)
        
        # Unflatten if PyTree structure exists
        if self.treedef is not None:
            return jax.tree.unflatten(self.treedef, self._split_flat_array(result_flat))
        else:
            return result_flat
    
    def _split_flat_array(self, flat: Float[Array, "state_dim"]) -> list[Array]:
        """
        Split a flattened array back into leaves matching the treedef.
        
        Helper method for unflattening.
        """
        if self.treedef is None or self.leaf_shapes is None:
            return [flat]
        
        # Split the flat array according to precomputed leaf sizes
        leaves = []
        offset = 0
        for shape, size in zip(self.leaf_shapes, self.leaf_sizes):
            leaf_flat = flat[offset:offset + size]
            leaves.append(leaf_flat.reshape(shape))
            offset += size
        
        return leaves
    
    @eqx.filter_jit
    @typechecked
    def evaluate_derivative(self, t: Float[Array, ""], check_bounds: bool = False) -> Float[Array, "state_dim"]:
        """
        Query history derivative y'(t) using the solver's native interpolation.
        
        Args:
            t: Query time
            check_bounds: If True, raises error when t is outside valid range.
            
        Returns:
            Interpolated derivative state at time t
        """
        # Optional bounds validation
        if check_bounds:
            from jax.experimental import checkify
            checkify.check(
                t >= self.t_min,
                "Query time {t} is before buffer start {t_min}",
                t=t, t_min=self.t_min
            )
            checkify.check(
                t <= self.t_max,
                "Query time {t} is after buffer end {t_max}",
                t=t, t_max=self.t_max
            )
            
        idx = self._find_segment(t)
        
        # Extract segment data
        t0 = self.ts[idx]
        t1 = self.t_ends[idx]
        y0 = self.y0s[idx]
        y1 = self.y1s[idx]
        k = self.ks[idx]
        
        # Build interpolation object
        if self.uses_k:
            dense_info = {'y0': y0, 'y1': y1, 'k': k}
        else:
            dense_info = {'y0': y0, 'y1': y1}
        
        interp = self.interpolation_cls(t0=t0, t1=t1, **dense_info)
        
        # Check if native derivative method exists
        if hasattr(interp, 'derivative'):
            return interp.derivative(t)
        else:
            # Fallback to AD if needed (though Diffrax interpolations should have it)
            return jax.jacfwd(interp.evaluate)(t)
    
    @property
    def t_min(self) -> Float[Array, ""]:
        """Earliest time in the buffer."""
        is_full = self.total_steps >= self.capacity
        start_idx = jnp.where(is_full, self.write_idx, 0)
        return self.ts[start_idx]
    
    @property
    def t_max(self) -> Float[Array, ""]:
        """Latest time in the buffer (end of last segment)."""
        last_idx = (self.write_idx - 1) % self.capacity
        return self.t_ends[last_idx]


# =============================================================================
# CompositeHistory: Combines function + computed history
# =============================================================================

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
