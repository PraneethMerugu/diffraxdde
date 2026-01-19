"""
RetardedWrapper: DDE solver middleware using Diffrax's AbstractWrappedSolver.

This module provides a solver wrapper that manages history buffer updates
during stepping, enabling the solution of Delay Differential Equations (DDEs).

Example:
    >>> def dde_vf(t, y, args):
    ...     history = args['history']
    ...     y_delayed = history.evaluate(t - 1.0)  # τ = 1.0
    ...     return -y_delayed
    >>> 
    >>> solver = RetardedWrapper(diffrax.Tsit5())
    >>> term = diffrax.ODETerm(dde_vf)
    >>> sol = diffrax.diffeqsolve(
    ...     term, solver, t0=0.0, t1=10.0, y0=jnp.array(1.0),
    ...     args={'initial_history': lambda t: jnp.array(1.0), 't0': 0.0}
    ... )
"""

import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
from beartype.typing import Any, Callable, ClassVar
from jaxtyping import Array, Float, PyTree, Bool

from ._history import DenseHistory, FunctionHistory, CompositeHistory
from ._typing import typechecked
from ._controller import JumpStepController, ConstantDelayJumpTracker, StateDependentJumpTracker

__all__ = ["RetardedWrapper", "RetardedState", "ddeint"]


# =============================================================================
# RetardedState: Extended solver state with history
# =============================================================================

class RetardedState(eqx.Module):
    """
    Extended solver state containing both inner solver state and history buffer.
    
    Attributes:
        solver_state: The wrapped solver's internal state
        history: CompositeHistory for evaluating delayed values
    """
    solver_state: Any
    history: CompositeHistory


# =============================================================================
# RetardedWrapper: AbstractWrappedSolver for DDEs
# =============================================================================

class RetardedWrapper(diffrax.AbstractWrappedSolver):
    """
    Wraps a Diffrax solver to enable solving Delay Differential Equations.
    
    This wrapper manages a history buffer that is updated after each solver step.
    The DDE vector field can access delayed values via `args['history'].evaluate(t)`.
    
    The wrapper delegates all solver properties (term_structure, interpolation_cls,
    order, etc.) to the wrapped solver, allowing it to be used transparently with
    any Diffrax solver.
    
    Attributes:
        solver: The inner Diffrax solver to wrap
        history_capacity: Maximum number of steps to store in history buffer
        
    Example:
        >>> solver = RetardedWrapper(diffrax.Tsit5(), history_capacity=1000)
        >>> 
        >>> def dde_vf(t, y, args):
        ...     tau = 1.0
        ...     history = args['history']
        ...     y_delayed = history.evaluate(t - tau)
        ...     return -y_delayed
        >>> 
        >>> term = diffrax.ODETerm(dde_vf)
        >>> sol = diffrax.diffeqsolve(
        ...     term, solver, t0=0.0, t1=10.0, dt0=0.1, y0=jnp.array(1.0),
        ...     args={
        ...         'initial_history': lambda t: jnp.array(1.0),
        ...         't0': 0.0,
        ...     }
        ... )
    """
    solver: diffrax.AbstractSolver
    history_capacity: int = eqx.field(static=True, default=1000)
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.history_capacity <= 0:
            raise ValueError(f"history_capacity must be positive, got {self.history_capacity}")
    
    # Delegate class attributes to inner solver
    @property
    def term_structure(self):
        return self.solver.term_structure
    
    @property
    def interpolation_cls(self):
        return self.solver.interpolation_cls
    
    @property
    def term_compatible_contr_kwargs(self):
        return self.solver.term_compatible_contr_kwargs
    
    def order(self, terms: PyTree[diffrax.AbstractTerm]) -> int | None:
        return self.solver.order(terms)
    
    def strong_order(self, terms: PyTree[diffrax.AbstractTerm]) -> float | None:
        return self.solver.strong_order(terms)
    
    def error_order(self, terms: PyTree[diffrax.AbstractTerm]) -> int | None:
        return self.solver.error_order(terms)
    
    def __getattr__(self, name: str) -> Any:
        """
        Delegate attribute access to the inner solver.
        
        This enables support for implicit solvers (delegating scan_kind, tableau)
        and other solver properties without explicit wrapper code.
        """
        return getattr(self.solver, name)

    
    def init(
        self,
        terms: PyTree[diffrax.AbstractTerm],
        t0: Float[Array, ""],
        t1: Float[Array, ""],
        y0: PyTree[Array],
        args: Any,
    ) -> RetardedState:
        """
        Initialize the solver state and history buffer.
        
        Args:
            terms: The ODE/DDE terms
            t0: Start time
            t1: End time  
            y0: Initial state
            args: Must contain:
                - 'initial_history': Callable[[t], y] for t < t0
                - 't0': The initial time (for CompositeHistory switching)
                
        Returns:
            RetardedState containing inner solver state and initialized history
        """
        # Extract initial history function from args
        initial_history_fn = args.get('initial_history', lambda t: y0)
        initial_history_dfn = args.get('initial_history_derivative', None)
        dde_t0 = args.get('t0', t0)
        
        # Create history components - pass y0 sample for automatic PyTree handling
        initial_history = FunctionHistory(
            func=initial_history_fn,
            dfunc=initial_history_dfn,
            y0_sample=y0,  # Pass sample for automatic PyTree handling
        )
        
        computed_history = DenseHistory.create(
            capacity=self.history_capacity,
            y0=y0,  # Pass sample for automatic treedef inference
            solver=self.solver,
        )
        
        history = CompositeHistory(
            initial_history=initial_history,
            computed_history=computed_history,
            t0=jnp.asarray(dde_t0),
        )
        
        # Initialize inner solver state
        # Inject history into args for the vector field
        augmented_args = self._augment_args(args, history)
        inner_state = self.solver.init(terms, t0, t1, y0, augmented_args)
        
        return RetardedState(
            solver_state=inner_state,
            history=history,
        )
    
    def step(
        self,
        terms: PyTree[diffrax.AbstractTerm],
        t0: Float[Array, ""],
        t1: Float[Array, ""],
        y0: PyTree[Array],
        args: Any,
        solver_state: RetardedState,
        made_jump: Bool[Array, ""] | bool,
    ) -> tuple[PyTree[Array], PyTree[Array] | None, dict, RetardedState, diffrax.RESULTS]:
        """
        Take a single step, then update history with the step's dense info.
        
        Args:
            terms: The ODE/DDE terms
            t0: Step start time
            t1: Step end time
            y0: State at t0
            args: Additional arguments (history is injected automatically)
            solver_state: RetardedState from previous step
            made_jump: Whether a discontinuity occurred at t0
            
        Returns:
            Tuple of (y1, error, dense_info, new_state, result)
        """
        # Extract current history and inner state
        history = solver_state.history
        inner_state = solver_state.solver_state
        
        # Inject current history into args for the vector field
        augmented_args = self._augment_args(args, history)
        
        # Call inner solver step
        y1, y_error, dense_info, new_inner_state, result = self.solver.step(
            terms, t0, t1, y0, augmented_args, inner_state, made_jump
        )
        
        # Update history with this step's dense info
        # dense_info contains {'y0', 'y1', 'k'} from the solver
        new_history = history.update(t0, t1, dense_info)
        
        # Package into new RetardedState
        new_state = RetardedState(
            solver_state=new_inner_state,
            history=new_history,
        )
        
        return y1, y_error, dense_info, new_state, result
    
    def func(
        self,
        terms: PyTree[diffrax.AbstractTerm],
        t0: Float[Array, ""],
        y0: PyTree[Array],
        args: Any,
    ) -> PyTree[Array]:
        """
        Evaluate the vector field at a point.
        
        Used by diffrax for initial step size selection.
        """
        # For func evaluation, we need history. If not available in args,
        # create a simple one using the initial history function.
        if 'history' not in args:
            initial_history_fn = args.get('initial_history', lambda t: y0)
            initial_history_dfn = args.get('initial_history_derivative', None)
            dde_t0 = args.get('t0', t0)
            
            initial_history = FunctionHistory(
                func=initial_history_fn,
                dfunc=initial_history_dfn,
                y0_sample=y0,
            )
            computed_history = DenseHistory.create(
                capacity=self.history_capacity,
                y0=y0,
                solver=self.solver,
            )
            history = CompositeHistory(
                initial_history=initial_history,
                computed_history=computed_history,
                t0=jnp.asarray(dde_t0),
            )
            args = self._augment_args(args, history)
        
        return self.solver.func(terms, t0, y0, args)
    
    def _augment_args(self, args: Any, history: CompositeHistory) -> dict:
        """
        Add history to the args dict for the vector field.
        
        Preserves any existing args while adding/updating 'history'.
        """
        if args is None:
            return {'history': history}
        elif isinstance(args, dict):
            return {**args, 'history': history}
        else:
            # args is some other type, wrap it
            return {'history': history, 'user_args': args}


# =============================================================================
# ddeint: Convenience function for solving DDEs
# =============================================================================

class StaticCallable(eqx.Module):
    func: Callable = eqx.field(static=True)
    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

@typechecked
def ddeint(
    # ... args ...
    terms: PyTree[diffrax.AbstractTerm],
    solver: diffrax.AbstractSolver,
    t0: float | Float[Array, ""],
    t1: float | Float[Array, ""],
    y0: PyTree[Array],
    initial_history: Callable[[Float[Array, ""]], PyTree[Array]],
    initial_history_derivative: Callable[[Float[Array, ""]], PyTree[Array]] = None,
    args: Any = None,
    dt0: float | Float[Array, ""] | None = None,
    history_capacity: int = 1000,
    constant_delays: tuple[float, ...] = None,
    jumps: list[float] = None,
    state_dependent_delay: Callable[[float, PyTree[Array]], float] = None,
    initial_jump_t: float = None,
    **kwargs,
) -> diffrax.Solution:
    """
    Solve a Delay Differential Equation using Diffrax.
    
    This is a convenience function that wraps the given solver with
    RetardedWrapper and handles history injection automatically.
    
    Args:
        terms: The DDE term (typically ODETerm with a DDE vector field)
        solver: Any Diffrax solver (will be wrapped with RetardedWrapper)
        # ... (other args same) ...
        constant_delays: Tuple of delays [tau1, tau2] if they are constant (enables exact stepping)
        jumps: List of known discontinuity times (optional)
        state_dependent_delay: Function tau(t, y) -> delay. Enables exact stepping for state-dependent delays.
        initial_jump_t: The time of the discontinuity that is being tracked (usually t0). checking t - tau = initial_jump_t.
        **kwargs: Additional arguments passed to diffeqsolve
        
    Returns:
        Diffrax Solution object
    """ 
    # Determine state dimension from y0
    y0_flat = jnp.atleast_1d(y0).reshape(-1)
    state_dim = y0_flat.shape[0]
    
    # Wrap solver if not already wrapped
    if not isinstance(solver, RetardedWrapper):
        wrapper = RetardedWrapper(solver, history_capacity=history_capacity)
    else:
        wrapper = solver
    
    # Build a placeholder history
    placeholder_initial = FunctionHistory(
        func=initial_history,
        dfunc=initial_history_derivative,
        y0_sample=y0,
    )
    placeholder_computed = DenseHistory.create(
        capacity=history_capacity,
        y0=y0,
        solver=wrapper.solver,
    )
    placeholder_history = CompositeHistory(
        initial_history=placeholder_initial,
        computed_history=placeholder_computed,
        t0=jnp.asarray(t0, dtype=jnp.float64),
    )
    
    # Augment args with history and required metadata
    if args is None:
        augmented_args = {}
    elif isinstance(args, dict):
        augmented_args = dict(args)
    else:
        augmented_args = {'user_args': args}
    
    augmented_args['history'] = placeholder_history
    # Wrap functions to be static PyTree leaves
    augmented_args['initial_history'] = StaticCallable(initial_history)
    if initial_history_derivative is not None:
        augmented_args['initial_history_derivative'] = StaticCallable(initial_history_derivative)
    else:
        augmented_args['initial_history_derivative'] = None
        
    augmented_args['t0'] = t0
    
    # Setup Step Controller if delays are provided
    stepsize_controller = kwargs.get('stepsize_controller', diffrax.PIDController(rtol=1e-5, atol=1e-5))
    
    if state_dependent_delay is not None:
        if initial_jump_t is None:
            # Default to tracking discontinuities originating from t0
            initial_jump_t = t0
            
        tracker = StateDependentJumpTracker(
            delay_fn=state_dependent_delay,
            t_prev_jump=initial_jump_t
        )
        stepsize_controller = JumpStepController(
            inner_controller=stepsize_controller,
            tracker=tracker
        )
        kwargs['stepsize_controller'] = stepsize_controller
        
    elif constant_delays is not None:
        # Create jumps if not provided
        if jumps is None:
            # Simple lattice generation
            generated_jumps = {float(t0)}
            min_tau = min(constant_delays)
            max_jumps = 1000
            
            valid_jumps = [float(t0)]
            seen = {float(t0)}
            
            if min_tau > 1e-6:
                i = 0
                while i < len(valid_jumps) and len(valid_jumps) < max_jumps:
                    curr = valid_jumps[i]
                    i += 1
                    if curr > t1:
                        continue
                        
                    for d in constant_delays:
                        nxt = curr + d
                        if nxt <= t1 + 1e-4 and nxt not in seen:
                            seen.add(nxt)
                            valid_jumps.append(nxt)
            
            valid_jumps.sort()
            jumps_array = jnp.array(valid_jumps)
        else:
            jumps_array = jnp.array(jumps)
            
        tracker = ConstantDelayJumpTracker(jumps_array)
        stepsize_controller = JumpStepController(
            inner_controller=stepsize_controller,
            tracker=tracker
        )
        
        # Update kwargs
        kwargs['stepsize_controller'] = stepsize_controller

    # Call diffeqsolve
    return diffrax.diffeqsolve(
        terms,
        wrapper,
        t0=t0,
        t1=t1,
        dt0=dt0,
        y0=y0,
        args=augmented_args,
        **kwargs,
    )

