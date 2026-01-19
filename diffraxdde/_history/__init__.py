"""
History management for delay differential equations.

This module provides various history buffer implementations optimized
for different use cases in DDE solving:

- `RingHistory`: Ring buffer with cubic Hermite interpolation (custom autodiff)
- `DenseHistory`: Ring buffer using Diffrax's native dense interpolation
- `FunctionHistory`: Wrapper for user-provided initial history functions
- `CompositeHistory`: Combines function and computed history
- `InterpolationHistory`: Wraps Diffrax interpolation objects
- `StackedInterpolationHistory`: For paged/chained DDE solving

Example:
    Basic usage with dense history:
    
    >>> from diffraxdde._history import DenseHistory
    >>> import diffrax
    >>> import jax.numpy as jnp
    >>> 
    >>> history = DenseHistory.create(
    ...     capacity=100,
    ...     y0=jnp.array([1.0, 0.0]),
    ...     solver=diffrax.Tsit5()
    ... )
    
    Using composite history for DDEs:
    
    >>> from diffraxdde._history import CompositeHistory, FunctionHistory, DenseHistory
    >>> 
    >>> initial = FunctionHistory(lambda t: jnp.array([1.0]), state_dim=1)
    >>> computed = DenseHistory.create(capacity=100, y0=jnp.array([1.0]))
    >>> history = CompositeHistory(initial, computed, t0=jnp.array(0.0))
"""

from ._base import AbstractHistory as AbstractHistory
from ._ring import RingHistory as RingHistory
from ._function import FunctionHistory as FunctionHistory
from ._dense import DenseHistory as DenseHistory
from ._composite import CompositeHistory as CompositeHistory
from ._interpolation import (
    InterpolationHistory as InterpolationHistory,
    StackedInterpolationHistory as StackedInterpolationHistory,
)

__all__ = [
    "AbstractHistory",
    "RingHistory",
    "DenseHistory",
    "FunctionHistory",
    "CompositeHistory",
    "InterpolationHistory",
    "StackedInterpolationHistory",
]
