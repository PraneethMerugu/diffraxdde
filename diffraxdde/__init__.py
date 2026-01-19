"""
DiffraxDDE: Delay Differential Equation solvers in JAX.

Built on top of Diffrax, providing efficient DDE solving with:
- JAX-native implementation (JIT, autodiff, GPU/TPU support)
- Multiple history buffer strategies
- Support for constant and state-dependent delays
- Stochastic DDEs (SDDEs)
- Neutral DDEs

Example:
    >>> import jax.numpy as jnp
    >>> import diffrax
    >>> from diffraxdde import ddeint, FunctionHistory
    >>>
    >>> # Mackey-Glass equation
    >>> def vector_field(t, y, args):
    ...     history = args['history']
    ...     y_delayed = history.evaluate(t - 2.0)
    ...     return 2.0 * y_delayed / (1 + y_delayed**9.7) - y
    >>>
    >>> sol = ddeint(
    ...     diffrax.ODETerm(vector_field),
    ...     diffrax.Tsit5 (),
    ...     t0=0.0,
    ...     t1=100.0,
    ...     y0=jnp.array([0.5]),
    ...     initial_history=lambda t: jnp.array([0.5]),
    ...     dt0=0.1,
    ...     saveat=diffrax.SaveAt(ts=jnp.linspace(0, 100, 1000)),
    ... )
"""

import importlib.metadata

# History management
from ._history import (
    AbstractHistory as AbstractHistory,
    CompositeHistory as CompositeHistory,
    DenseHistory as DenseHistory,
    FunctionHistory as FunctionHistory,
    InterpolationHistory as InterpolationHistory,
    RingHistory as RingHistory,
    StackedInterpolationHistory as StackedInterpolationHistory,
)

# Solver wrapper
from ._wrapper import (
    ddeint as ddeint,
    RetardedState as RetardedState,
    RetardedWrapper as RetardedWrapper,
)
from ._paged_solver import paged_ddeint

# Step controller for discontinuity tracking
from ._controller import (
    ConstantDelayJumpTracker as ConstantDelayJumpTracker,
    JumpStepController as JumpStepController,
    StateDependentJumpTracker as StateDependentJumpTracker,
)

# Typing utilities
from ._typing import (
    BEARTYPE_AVAILABLE as BEARTYPE_AVAILABLE,
    typechecked as typechecked,
)

try:
    __version__ = importlib.metadata.version("diffraxdde")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.1.0-dev"

__all__ = [
    # History classes
    "AbstractHistory",
    "CompositeHistory",
    "DenseHistory",
    "FunctionHistory",
    "InterpolationHistory",
    "RingHistory",
    "StackedInterpolationHistory",
    # Solver
    "ddeint",
    "RetardedState",
    "RetardedWrapper",
    # Step controller
    "ConstantDelayJumpTracker",
    "JumpStepController",
    "StateDependentJumpTracker",
    # Typing
    "BEARTYPE_AVAILABLE",
    "typechecked",
    # Version
    "__version__",
]
