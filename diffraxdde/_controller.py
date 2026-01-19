
import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
import optimistix
from typing import Optional, Any, Callable
from jaxtyping import Array, Float, PyTree

__all__ = ["JumpStepController", "ConstantDelayJumpTracker", "StateDependentJumpTracker"]

class AbstractJumpTracker(eqx.Module):
    """
    Interface for tracking discontinuities (jumps) in DDEs.
    """
    def next_jump(self, t: Float[Array, ""], y: PyTree[Array], args: Any) -> Float[Array, ""]:
        """
        Returns the time of the closest future discontinuity > t.
        If no future jump is found, returns infinity.
        """
        raise NotImplementedError

class ConstantDelayJumpTracker(AbstractJumpTracker):
    """
    Tracks jumps for constant delays using a pre-defined set of jumps.
    
    Since constant delays generate a predictable lattice of discontinuities
    (t0, t0+tau, t0+2tau...), we can theoretically pre-calculate them.
    However, for infinite time checking, we need a dynamic approach.
    
    For now, this implementation assumes a finite set of jumps is sufficient
    or that the user provides a generator logic. 
    To be robust without infinite arrays, we can use a "next valid jump" logic
    based on the observation that jumps are spaced by at least min(delays).
    """
    jumps: Float[Array, " n_jumps"]
    
    def __init__(self, t0: float, delays: tuple[float, ...], tmax: float = 1000.0):
        # Generate jumps up to tmax
        # TODO: This is a simplification. A proper implementation would lazy-load.
        # But for JIT compatibility, static arrays are best.
        # We'll generate a reasonable number of jumps.
        
        # BFS to generate jumps: start specific t0.
        # S_0 = {t0}
        # S_{k+1} = S_k U {t + d | t in S_k, d in delays}
        # Limit by tmax.
        
        # Simple generation in Python (runs at trace time)
        found_jumps = {float(t0)}
        processing = [float(t0)]
        min_delay = min(delays) if delays else 1.0
        
        # Limit iteration depth to avoid explosion
        # If tmax is large and delays small, this is huge.
        # Strategy: Just store the lattice basis?
        # No, let's just support provided jumps for now + first few orders.
        # If we need robust long-time integration, we need a smarter tracker.
        
        # Compromise: Generate up to N jumps.
        current_jumps = [float(t0)]
        all_jumps = {float(t0)}
        
        # Generate iteratively until we exceed tmax
        # For simplicity in this v1, we assume the user/wrapper assists 
        # or we generate a "sufficient" buffer.
        pass

    @classmethod
    def create(cls, t0: float, delays: tuple[float, ...], t1: float):
        # Factory to generate jumps up to t1
        points = {float(t0)}
        if not delays:
            return cls(jnp.array([float(t0)]))
            
        # Generative loop (BFS)
        queue = [float(t0)]
        # Use a limit to prevent hangs
        curr_t = float(t0)
        
        # Heuristic: simple linear generation if only 1 delay
        if len(delays) == 1:
            tau = delays[0]
            # range(t0, t1 + tau, tau)
            count = int((t1 - t0) / tau) + 2
            jumps = [t0 + i * tau for i in range(count)]
            return cls(jnp.array(jumps))
            
        # Multiple delays: brute force BFS (safe for reasonable time horizons)
        # Verify if 1000 limits is enough.
        # For the test case: t0=0, t1=2, delay=1. Jumps: 0, 1, 2.
        
        # We will use a simplified approach: just rely on `jumps` arg passed to init
        # But we need to conform to `__init__`.
        # Let's fix __init__ to take the array.
        pass
        
    def __init__(self, jumps: Float[Array, " n"]):
        self.jumps = jumps
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.jumps.size == 0:
            raise ValueError("jumps array must not be empty")
        # Check if sorted (with tolerance for numerical errors)
        diffs = jnp.diff(self.jumps)
        if not jnp.all(diffs >= -1e-10):
            raise ValueError("jumps array must be sorted in ascending order")
    def next_jump(self, t: Float[Array, ""], y: PyTree[Array], args: Any) -> Float[Array, ""]:
        # Find smallest jump > t + tol
        tol = 1e-6
        
        # We want min(j where j > t+tol)
        # Use vmap and where
        
        # Initialize with infinity
        candidates = jnp.where(self.jumps > t + tol, self.jumps, jnp.inf)
        return jnp.min(candidates)

class StateDependentJumpTracker(AbstractJumpTracker):
    """
    Tracks jumps for state dependent delays: t - tau(t, y) - t_prev = 0.
    
    Solves for next jump time using Optimistix.
    """
    delay_fn: Callable
    t_prev_jump: float # We track the *source* jump. 
    # NOTE: Tracking *all* previous jumps for state dependent delays is complex.
    # Usually we care about the most recent relevant discontinuity propagating.
    # For a history discontinuity at t0, we look for t such that t - tau(t, y(t)) = t0.
    
    def __init__(self, delay_fn, t_prev_jump):
        self.delay_fn = delay_fn
        self.t_prev_jump = t_prev_jump

    def next_jump(self, t: Float[Array, ""], y: PyTree[Array], args: Any) -> Float[Array, ""]:
        # Solve f(t_next) = t_next - tau(t_next, y_predicted) - t_prev_jump = 0
        # We need to approximate y(t_next).
        # We use constant extrapolation y(t_next) approx y(t) for finding the root.
        # This is a simplification but allowing the step controller to approach the root.
        
        def root_fn(ti, _):
            # ti is scalar time
            # We assume y is constant y (from args or closure? closure is safer for simple usage)
            # But y varies. 
            # We use the 'y' passed to next_jump.
            tau = self.delay_fn(ti, y) # shape (1,) or ()
            val = ti - tau - self.t_prev_jump
            return val
            
        # Initial guess: t + tau_current
        # assumption: tau doesn't change wildly.
        # t_prev_jump = t - tau_old
        # t_next - tau_new = t_prev_jump
        # if tau constant: t_next = t_prev_jump + tau
        tau_curr = self.delay_fn(t, y)
        guess = self.t_prev_jump + tau_curr
        
        # Constraint: next_jump must be > t.
        # If guess <= t, we might have already passed it or tau decreased.
        # We search forward.
        
        solver = optimistix.Newton(rtol=1e-4, atol=1e-4) # Moderate precision for step control
        
        sol = optimistix.root_find(
            root_fn,
            solver,
            y0=guess,
            max_steps=20,
            throw=False 
        )
        
        # If converged, valid.
        # Check if > t
        is_future = sol.value > t + 1e-5
        
        return jnp.where((sol.result == optimistix.RESULTS.successful) & is_future, sol.value, jnp.inf)

class JumpControllerState(eqx.Module):
    next_jump: Float[Array, ""]
    t: Float[Array, ""]
    inner_state: Any
    args: Any

class JumpStepController(diffrax.AbstractAdaptiveStepSizeController):
    inner_controller: diffrax.AbstractStepSizeController
    tracker: AbstractJumpTracker
    jump_tol: float = 1e-6
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.jump_tol <= 0:
            raise ValueError(f"jump_tol must be positive, got {self.jump_tol}")
    
    @property
    def rtol(self): return getattr(self.inner_controller, 'rtol', 1.0)
    
    @property
    def atol(self): return getattr(self.inner_controller, 'atol', 1.0)
    
    @property
    def norm(self): return getattr(self.inner_controller, 'norm', None)
    
    def init(self, terms, t0, t1, y0, dt0, args, func, error_order):
        # Delegate to inner controller
        t_next, inner_state = self.inner_controller.init(terms, t0, t1, y0, dt0, args, func, error_order)
        
        # Initialize our state
        next_jump = self.tracker.next_jump(t0, y0, args)
        
        # Check clamping for initial step
        # t_next is the proposed end of first step (t0 + dt0 usually)
        dist = next_jump - t0
        
        # Logic similar to adapt_step_size
        crossing = (t_next > next_jump) & (dist > self.jump_tol)
        
        final_t_next = jnp.where(crossing, next_jump, t_next)
        
        # Wrap state
        new_state = JumpControllerState(
            next_jump=next_jump,
            t=t0, # Initial state corresponds to t0
            inner_state=inner_state,
            args=args
        )
        
        return final_t_next, new_state

    def wrap(self, direction: Array) -> "JumpStepController":
        inner = self.inner_controller.wrap(direction)
        return eqx.tree_at(lambda s: s.inner_controller, self, inner)
        
    def adapt_step_size(self, tprev, tnext, y, y1, args, y_error, error_order, controller_state):
        # Diffrax v0.7+ signature: (tprev, tnext, y, y1, args, y_error, error_order, controller_state)
        # Returns: (keep_step, tprev, tnext, made_jump, controller_state, result)
        
        # 1. Inner Adaptation
        inner_result = self.inner_controller.adapt_step_size(
            tprev, tnext, y, y1, args, y_error, error_order, controller_state.inner_state
        )
        
        keep_step = inner_result[0]
        inner_tprev = inner_result[1]
        inner_tnext = inner_result[2]
        made_jump = inner_result[3]
        inner_next_state = inner_result[4]
        result_code = inner_result[5]
        
        # 2. Check discontinuity
        next_jump = controller_state.next_jump
        
        # Distance logic
        # Check if proposed tnext crosses next_jump
        stepped_past = inner_tnext > next_jump + self.jump_tol
        
        def _handle_crossing():
            # Failure due to jump crossing.
            # Reject step. Propose new step ending EXACTLY at jump.
            new_keep_step = jnp.array(False, dtype=jnp.bool_)
            new_tnext = next_jump
            
            # Wrap inner state (it changed during inner adapt)
            new_state = eqx.tree_at(
                lambda s: s.inner_state, 
                controller_state, 
                inner_next_state
            )
            
            return (new_keep_step, inner_tprev, new_tnext, made_jump, new_state, result_code)
            
        def _handle_normal():
            # If we stepped past, we reject (handled above).
            
            current_t = jnp.where(keep_step, tnext, tprev)
            dist_from_current = next_jump - current_t
            
            # Clamp inner_tnext to not exceed next_jump
            clamped_tnext = jnp.where(
                (inner_tnext > next_jump) & (dist_from_current > self.jump_tol),
                next_jump,
                inner_tnext
            )
            
            # Enforce strictly monotonic progress to avoid Zeno/infinite loops
            # If clamped_tnext <= current_t due to precision or 0-step proposal, force minimum progress
            min_next = current_t + jnp.finfo(current_t.dtype).eps * 10 
            clamped_tnext = jnp.maximum(clamped_tnext, min_next)
            
            # Update next_jump if we accepted the step
            def _get_new_jump():
                return self.tracker.next_jump(tnext, y1, args)
            
            def _keep_old_jump():
                return next_jump
                
            updated_next_jump = jax.lax.cond(keep_step, _get_new_jump, _keep_old_jump)
            updated_t = jnp.where(keep_step, tnext, controller_state.t) 
            
            new_state = JumpControllerState(
                next_jump=updated_next_jump,
                t=updated_t,
                inner_state=inner_next_state,
                args=args
            )
            
            return (keep_step, inner_tprev, clamped_tnext, made_jump, new_state, result_code)

        # Logic branching
        res = jax.lax.cond(
            stepped_past,
            _handle_crossing,
            _handle_normal
        )
        
        return res

    def init_state(self, t0, t1, y0, args) -> JumpControllerState:
         inner_state = self.inner_controller.init_state(t0, t1, y0, args)
         next_jump = self.tracker.next_jump(t0, y0, args)
         return JumpControllerState(
             next_jump=next_jump, 
             t=t0, 
             inner_state=inner_state, 
             args=args
        )

    def update_state(self, state, dt, y, fraction, local_error, *args):
         inner_inner_state = self.inner_controller.update_state(
             state.inner_state, dt, y, fraction, local_error, *args
         )
         new_t = state.t + dt
         # y is the value at new_t
         next_jump = self.tracker.next_jump(new_t, y, state.args)
         return JumpControllerState(
             next_jump=next_jump, 
             t=new_t, 
             inner_state=inner_inner_state, 
             args=state.args
        )
