"""History wrappers for Diffrax interpolation objects.

This module provides two history wrappers:
1. InterpolationHistory: Wraps a single Diffrax DenseInterpolation
2. StackedInterpolationHistory: Wraps stacked interpolations from jax.lax.scan
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
from jaxtyping import Array, Float

from .._typing import typechecked

__all__ = ["InterpolationHistory", "StackedInterpolationHistory"]


class InterpolationHistory(eqx.Module):
    """
    Wraps a Diffrax DenseInterpolation object to comply with the AbstractHistory protocol.
    
    This enables "Chained History" for DDEs:
    1. Solve for time window [t0, t1] -> get Solution
    2. Wrap solution.interpolation in InterpolationHistory
    3. Use as initial_history for [t1, t2]
    
    This allows handling unbounded history (variable delays) without complex paging logic.
    """
    interpolation: diffrax.DenseInterpolation
    state_dim: int = eqx.field(static=True)
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {self.state_dim}")
    
    @typechecked
    def evaluate(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        """
        Evaluate the history at time t using the underlying interpolation.
        """
        result = self.interpolation.evaluate(t)
        return jnp.atleast_1d(result).reshape(self.state_dim)

    @typechecked
    def evaluate_derivative(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        """
        Evaluate the derivative at time t.
        """
        # Check for native derivative method (Diffrax interpolations should have this)
        if hasattr(self.interpolation, 'derivative'):
            result = self.interpolation.derivative(t)
        else:
            # Fallback to autograd if necessary (shouldn't be for standard solvers)
            result = jax.jacfwd(self.interpolation.evaluate)(t)
            
        return jnp.atleast_1d(result).reshape(self.state_dim)


class StackedInterpolationHistory(eqx.Module):
    """
    Wraps a set of "stacked" DenseInterpolation objects (e.g. from jax.vmap or jax.lax.scan).
    
    This is the core component for "Paged History" or "JIT-Chained" DDE solving.
    When using jax.lax.scan to solve a DDE in chunks, the output is a "stack" of solutions.
    This class wraps that stack and automatically routes evaluate(t) to the correct chunk.
    
    Attributes:
        stacked_interpolation: The interpolation object where leaves have shape (num_chunks, ...).
        t_start: Global start time of the first chunk.
        chunk_size: Duration of each chunk (assumed uniform).
        num_chunks: Number of chunks in the stack.
        state_dim: Dimension of the state vector.
    """
    stacked_interpolation: diffrax.DenseInterpolation
    t_start: Float[Array, ""]
    chunk_size: Float[Array, ""]
    num_chunks: int = eqx.field(static=True)
    state_dim: int = eqx.field(static=True)
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.num_chunks <= 0:
            raise ValueError(f"num_chunks must be positive, got {self.num_chunks}")
        if self.state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {self.state_dim}")
    
    @typechecked
    def evaluate(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        """
        Evaluate the history at time t by selecting the correct chunk.
        """
        # 1. Calculate chunk index
        rel_t = t - self.t_start
        chunk_idx = jnp.floor(rel_t / self.chunk_size).astype(int)
        
        # 2. Clip index to valid range
        chunk_idx = jnp.clip(chunk_idx, 0, self.num_chunks - 1)
        
        # 3. Extract the slice for this chunk
        def slice_leaf(leaf):
            return leaf[chunk_idx]
            
        local_interp = jax.tree_util.tree_map(slice_leaf, self.stacked_interpolation)
        
        # 4. Evaluate the extracted interpolation
        result = local_interp.evaluate(t)
        return jnp.atleast_1d(result).reshape(self.state_dim)

    @typechecked
    def evaluate_derivative(self, t: Float[Array, ""]) -> Float[Array, "dim"]:
        """
        Evaluate the derivative at time t.
        """
        rel_t = t - self.t_start
        chunk_idx = jnp.floor(rel_t / self.chunk_size).astype(int)
        chunk_idx = jnp.clip(chunk_idx, 0, self.num_chunks - 1)
        
        def slice_leaf(leaf):
            return leaf[chunk_idx]
            
        local_interp = jax.tree_util.tree_map(slice_leaf, self.stacked_interpolation)
        
        # Check for native derivative
        if hasattr(local_interp, 'derivative'):
            result = local_interp.derivative(t)
        else:
            result = jax.jacfwd(local_interp.evaluate)(t)
            
        return jnp.atleast_1d(result).reshape(self.state_dim)
