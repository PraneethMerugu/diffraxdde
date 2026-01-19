"""Function-based history for initial conditions."""

import jax
import jax.numpy as jnp
import equinox as eqx
from beartype.typing import Callable, Optional, Any
from jaxtyping import Array, Float, PyTree

from .._typing import typechecked

__all__ = ["FunctionHistory"]

# Configuration constants  
_FD_EPSILON_ABS = 1e-8  # Absolute epsilon for finite differences
_FD_EPSILON_REL = 1e-8  # Relative epsilon (fraction of |t|)


class FunctionHistory(eqx.Module):
    """
    History defined by a user-provided function.
    
    Used for initial conditions before t0 in DDE problems, where the
    history φ(t) for t < t0 is typically given analytically.
    
    Supports both flat arrays and PyTree outputs.
    
    Example:
        >>> # Flat array
        >>> history = FunctionHistory(lambda t: jnp.ones(2), state_dim=2)
        >>> # PyTree
        >>> def hist_fn(t): return {'pos': jnp.array([1.0]), 'vel': jnp.array([0.0])}
        >>> history = FunctionHistory(hist_fn, y0_sample={'pos': jnp.array([1.0]), 'vel': jnp.array([0.0])})
    """
    func: Callable[[Float[Array, ""]], PyTree[Array]] = eqx.field(static=True)
    state_dim: int = eqx.field(static=True, default=None)
    dfunc: Optional[Callable[[Float[Array, ""]], PyTree[Array]]] = eqx.field(static=True, default=None)
    treedef: Any = eqx.field(static=True, default=None)
    leaf_shapes: tuple[tuple[int, ...],  ...] = eqx.field(static=True, default=None)
    
    def __init__(
        self,
        func: Callable,
        dfunc: Optional[Callable] = None,
        state_dim: int = None,
        y0_sample: PyTree[Array] = None,
    ):
        self.func = func
        self.dfunc = dfunc
        
        # Infer structure from sample if provided
        if y0_sample is not None:
            flat_leaves, treedef = jax.tree.flatten(y0_sample)
            leaf_shapes = tuple(tuple(int(s) for s in leaf.shape) for leaf in flat_leaves)
            state_dim = sum(leaf.size for leaf in flat_leaves)
            self.treedef = treedef
            self.leaf_shapes = leaf_shapes
            self.state_dim = state_dim
        else:
            if state_dim is None:
                raise ValueError("Either state_dim or y0_sample must be provided")
            self.state_dim = state_dim
            self.treedef = None
            self.leaf_shapes = None
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.state_dim is not None and self.state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {self.state_dim}")
    
    @typechecked
    def evaluate(self, t: Float[Array, ""]) -> PyTree[Array]:
        """Evaluate the history function at time t."""
        result = self.func(t)
        # Result is already in the correct structure from the user function
        # No need to reshape if it's a PyTree
        if self.treedef is None:
            # Flat array case - ensure correct shape
            return jnp.atleast_1d(result).reshape(self.state_dim)
        else:
            # PyTree case - return as-is
            return result

    @typechecked
    def evaluate_derivative(self, t: Float[Array, ""]) -> PyTree[Array]:
        """
        Evaluate the derivative of the history function at time t.
        
        If dfunc is provided, uses that. Otherwise, uses finite differences.
        """
        if self.dfunc is not None:
            result = self.dfunc(t)
            if self.treedef is None:
                return jnp.atleast_1d(result).reshape(self.state_dim)
            else:
                return result
        else:
            # Fallback to finite differences
            eps = jnp.maximum(_FD_EPSILON_ABS, jnp.abs(t) * _FD_EPSILON_REL)
            y_plus = self.func(t + eps)
            y_minus = self.func(t - eps)
            
            if self.treedef is None:
                result = (y_plus - y_minus) / (2 * eps)
                return jnp.atleast_1d(result).reshape(self.state_dim)
            else:
                # PyTree finite difference
                return jax.tree.map(lambda yp, ym: (yp - ym) / (2 * eps), y_plus, y_minus)
