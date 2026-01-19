"""
Example 8: Stacked Paged History (JIT Chaining Integration)

Demonstrates the production-grade "Paged History" architecture:
1. Define a problem $y'(t) = -y(t-1)$.
2. Solve it in chunks using `jax.lax.scan` (fully JIT-compiled).
3. Wrap the resulting "stacked" solution in `StackedInterpolationHistory`.
4. Verify we can lookup values anywhere in the history.

This architecture enables infinite-horizon solving with high performance.
"""

import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from diffraxdde.interpolation_history import InterpolationHistory
from diffraxdde.stacked_history import StackedInterpolationHistory
from diffraxdde import ddeint

def paged_history_example():
    print("Running Paged History Integration (JIT Scan -> Stacked History)...")
    
    # --- Part 1: The JIT-Compiled Solver ---
    # Equation: y'(t) = -y(t-1)
    # Chunk size: 1.0
    # Num chunks: 10 (Solve t=0 to t=10)
    
    chunk_size = 1.0
    num_chunks = 10
    max_steps_per_chunk = 1000
    
    # Vector Field
    def vector_field(t, y, args):
        # Note: Inside the scan loop, we only have access to history from the PREVIOUS chunk.
        # This suffices for delays <= chunk_size.
        prev_history = args['history']
        return -prev_history.evaluate(t - 1.0)
    
    # The Body of the Scan Loop
    def scan_body(carry, chunk_idx):
        prev_sol = carry
        t_start = chunk_idx * chunk_size
        t_end = (chunk_idx + 1) * chunk_size
        
        # 1. Wrap previous solution as history
        # (This is lightweight, just wrapping a PyTree)
        history = InterpolationHistory(interpolation=prev_sol.interpolation, state_dim=1)
        
        # 2. Get unpadded start state
        y0 = prev_sol.interpolation.evaluate(t_start).reshape(1)
        
        # 3. Solve Chunk
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(vector_field),
            diffrax.Tsit5(),
            t0=t_start,
            t1=t_end,
            dt0=0.01,
            y0=y0,
            args={'history': history},
            max_steps=max_steps_per_chunk,
            # Key: We keep dense interpolation for history stacking
            saveat=diffrax.SaveAt(t1=True, dense=True) 
        )
        
        return sol, sol

    # Initial Condition: y(t)=1 for t<=0
    # We create a dummy solution for chunk [-1, 0]
    dummy_term = diffrax.ODETerm(lambda t, y, args: jnp.zeros_like(y))
    dummy_sol = diffrax.diffeqsolve(
        dummy_term, diffrax.Tsit5(), t0=-1.0, t1=0.0, dt0=0.1, y0=jnp.array([1.0]),
        max_steps=max_steps_per_chunk,
        saveat=diffrax.SaveAt(t1=True, dense=True)
    )

    # Compile and Run
    print("Compiling scan loop...")
    scan_func = jax.jit(lambda: jax.lax.scan(
        scan_body, 
        dummy_sol, 
        jnp.arange(num_chunks, dtype=jnp.float32)
    ))
    
    final_sol, stacked_sols = scan_func()
    print("Solver finished.")
    
    # --- Part 2: Unified History Wrapper ---
    # Now we have `stacked_sols`. 
    # Its interpolation is a PyTree where leaves have shape (num_chunks, ...).
    
    full_history = StackedInterpolationHistory(
        stacked_interpolation=stacked_sols.interpolation,
        t_start=jnp.array(0.0),
        chunk_size=jnp.array(chunk_size),
        num_chunks=num_chunks,
        state_dim=1
    )
    print("History wrapper created.")
    
    # --- Part 3: Verification ---
    # Let's query the history at various points and plot it
    ts_test = jnp.linspace(0, 10, 200)
    
    # Vmap the evaluate method over test times
    ys_test = jax.vmap(full_history.evaluate)(ts_test)
    ys_test = ys_test.flatten()
    
    return ts_test, ys_test

if __name__ == "__main__":
    ts, ys = paged_history_example()
    
    # Plotting
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(10, 6))
    plt.plot(ts, ys, 'b-', linewidth=2, label="Stacked History Output")
    plt.title("Paged History Verification: $y'(t) = -y(t-1)$")
    plt.xlabel("Time")
    plt.ylabel("y(t)")
    plt.grid(True)
    plt.legend()
    
    plt.savefig("paged_history_verification.png", dpi=150)
    print("Saved plot to paged_history_verification.png")
