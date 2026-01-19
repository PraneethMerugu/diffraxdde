
import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax
from typing import Callable, Any, Optional
from jaxtyping import Array, Float, PyTree

from ._history import (
    InterpolationHistory,
    StackedInterpolationHistory,
    FunctionHistory,
    CompositeHistory
)
from ._wrapper import ddeint

class PagedSolution(eqx.Module):
    """
    Solution object for paged DDE solving.
    """
    ts: Float[Array, " num_steps"]
    ys: PyTree[Array] # (num_steps, state_dim)
    interpolation: StackedInterpolationHistory
    stats: dict[str, Any]

def paged_ddeint(
    terms: diffrax.AbstractTerm,
    solver: diffrax.AbstractSolver,
    t0: float,
    t1: float,
    y0: PyTree[Array],
    initial_history: Callable[[float], PyTree[Array]],
    chunk_size: float,
    dt0: float = None,
    args: Any = None,
    max_steps_per_chunk: int = 4096,
    initial_history_derivative: Callable[[float], PyTree[Array]] = None,
    num_chunks: int = None,
    **kwargs
) -> PagedSolution:
    """
    Solve a DDE in chunks using jax.lax.scan for memory efficiency and JIT compilation.
    
    This function splits the integration interval [t0, t1] into chunks of size `chunk_size`.
    Each chunk is solved sequentially, carrying the dense output of the previous chunk
    as valid history for the current chunk.
    
    CONSTRAINT: max_delay must be <= chunk_size.
    
    Args:
        terms: DDE/ODE terms
        solver: Diffrax solver
        t0: Start time
        t1: End time
        y0: Initial state
        initial_history: History function for t < t0
        chunk_size: Duration of each paged segment
        dt0: Initial step size
        args: User arguments
        max_steps_per_chunk: Max steps for *each* chunk's solve
        num_chunks: (Optional) Explicit number of chunks. Required if t0/t1 are tracers.
        **kwargs: Passed to ddeint/diffeqsolve
        
    Returns:
        PagedSolution containing stacked history.
    """
    
    # 1. Setup Chunking
    if num_chunks is None:
        try:
            total_duration = t1 - t0
            num_chunks = int(jnp.ceil(total_duration / chunk_size))
        except Exception:
            raise ValueError(
                "Cannot determine num_chunks statically from t0/t1/chunk_size "
                "(they might be JAX tracers). Please pass 'num_chunks' explicitly."
            )
    
    # Ensure y0 is consistent
    y0 = jax.tree.map(jnp.asarray, y0)
    
    # 2. Define Scan Body
    def scan_body(carry, chunk_idx):
        # Carry contains: (t_prev_end, y_prev_end, prev_interpolation)
        prev_t_end, prev_y_end, prev_interp_wrapper = carry
        
        t_start = prev_t_end
        t_end = t_start + chunk_size
        
        # Construct History for this chunk
        # It combines initial_history (for very old times) 
        # with prev_interpolation (for recent past: [t_start-chunk_size, t_start])
        
        # Note: prev_interp_wrapper is an InterpolationHistory object
        # We need to construct a CompositeHistory that switches logic.
        # But wait, CompositeHistory expects ONE 'computed' history.
        # Here 'computed' history effectively becomes 'initial_history' for the next step.
        
        # Strategy:
        # Create a new CompositeHistory where:
        # initial_history = prev_interp_wrapper (covers [t-chunk, t])
        # computed_history = (will be created by ddeint)
        # BUT: What if we need history from BEFORE t-chunk? (i.e. > 1 chunk ago)
        # Current constraint: max_delay <= chunk_size.
        # So we only EVER need history from the immediate previous chunk.
        # However, for the VERY FIRST chunk, we need the user's initial_history.
        
        # To handle the first chunk vs subsequent chunks uniformly:
        # We can wrap the `initial_history` callable.
        
        def history_branch(t_query):
            # This logic runs inside the solver for the CURRENT chunk.
            # If t_query < t_start, we need history.
            
            # Since we use ddeint inside, it AUTOMATICALLY handles the "current chunk" history
            # via its own DenseHistory. We just need to provide valid data for t < t_start.
            
            # Issue: prev_interp_wrapper only covers [t_start - chunk_size, t_start].
            # If t_query < t_start - chunk_size, we fall off the edge.
            # Assuming max_delay <= chunk_size protects us.
            
            # However, for the VERY FIRST chunk (chunk_idx=0), 'prev_interp_wrapper' is dummy.
            # We need to switch between "True Initial History" and "Previous Chunk".
            
            # Simpler approach:
            # We pass `prev_interp_wrapper` as the `initial_history` argument to `ddeint`.
            # `ddeint` wraps it in FunctionHistory.
            # But FunctionHistory expects a callable.
            # So we create a callable.
            pass

        # We need to know if we are in the first chunk or not.
        # But scan requires uniform shapes.
        # We can construct a CompositeHistory that chains things? No, too complex type.
        
        # Solution: 
        # Create a "RollingHistory" callable.
        def rolling_history_fn(t):
            # If we are strictly obeying max_delay <= chunk_size:
            # We ONLY look at prev_interp_wrapper.
            # BUT: for chunk 0, prev_interp_wrapper is invalid/dummy.
            
            # Use jax.lax.cond based on t. 
            # Actually, we can use the `prev_interp_wrapper.evaluate(t)` directly.
            # If it's chunk 0, we can ensure prev_interp_wrapper is actually a wrapper around 
            # the USER's initial_history? No, InterpolationHistory wraps a DenseInterpolation.
            
            # Hybrid approach:
            # We carry a flag or index.
            # If chunk_idx == 0: use user_initial_history(t)
            # Else: use prev_interp_wrapper.evaluate(t)
            
            return jax.lax.cond(
                chunk_idx == 0,
                lambda: initial_history(t), # User provided function
                lambda: prev_interp_wrapper.evaluate(t) # Previous chunk interpolation
            )
        
        # Solve the chunk using ddeint
        # ddeint creates a DenseHistory for [t_start, t_end]
        # and uses rolling_history_fn for t < t_start
        sol = ddeint(
            terms,
            solver,
            t0=t_start,
            t1=t_end,
            y0=prev_y_end,
            initial_history=rolling_history_fn,
            dt0=dt0,
            args=args,
            max_steps=max_steps_per_chunk,
            saveat=diffrax.SaveAt(t1=True, dense=True), # Try to save dense info
            **kwargs
        )
        
        # Prepare for next step
        new_y_end = sol.ys[-1] # Shape (state_dim,)
        
        # Wrap THIS chunk's interpolation to be the NEXT chunk's history
        # We need to determine state_dim.
        state_dim = jnp.size(new_y_end)
        new_interp_wrapper = InterpolationHistory(
            interpolation=sol.interpolation,
            state_dim=state_dim
        )
        
        new_carry = (t_end, new_y_end, new_interp_wrapper)
        
        # Output: We want to stack the interpolations
        return new_carry, sol
    
    # 3. Initialize Carry
    # We need a dummy InterpolationHistory for the first step (which won't use it).
    # Create a dummy solution to get a valid structure.
    dummy_sol = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, args: 0*y), 
        solver, 
        t0=t0, t1=t0+1e-3, dt0=1e-3, y0=y0,
        max_steps=max_steps_per_chunk,
        saveat=diffrax.SaveAt(dense=True)
    )
    dummy_interp = InterpolationHistory(
        interpolation=dummy_sol.interpolation,
        state_dim=jnp.size(y0)
    )
    
    init_carry = (jnp.asarray(t0), y0, dummy_interp)
    
    # 4. Run Scan
    final_carry, stack_sol = jax.lax.scan(
        scan_body,
        init_carry,
        jnp.arange(num_chunks)
    )
    
    # 5. Pack Result
    # stack_sol.interpolation is the stacked tree.
    stacked_hist = StackedInterpolationHistory(
        stacked_interpolation=stack_sol.interpolation,
        t_start=jnp.asarray(t0),
        chunk_size=jnp.asarray(chunk_size),
        num_chunks=num_chunks,
        state_dim=jnp.size(y0)
    )
    
    # For user convenience, we should provide sample ts/ys ?
    # Currently just returning the structure.
    # Let's return a simple structure.
    
    return PagedSolution(
        ts=jnp.linspace(t0, t1, num_chunks+1), # Approximate
        ys=stack_sol.ys, # This might be (num_chunks, 1, dim) depending on SaveAt
        interpolation=stacked_hist,
        stats={}
    )

