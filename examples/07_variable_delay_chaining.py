"""
Example 7: Variable Delay with Chained History

Demonstrates how to solve DDEs with growing/variable delays by chaining
solutions.

Equation:
    y'(t) = -y(t - τ(t))
    
    where τ(t) = 1.0 + 0.1 * t
    (Delay grows with time)

Strategy:
1. Solve for t in [0, 20]. History comes from user function.
2. Solve for t in [20, 60]. History comes from first solution (Chained).
"""

import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint
from diffraxdde.interpolation_history import InterpolationHistory

def variable_delay_chaining():
    print("Solving Variable Delay DDE with Chaining Strategy")
    print("Equation: y'(t) = -y(t - (1.0 + 0.1 * t))")
    
    # 1. Define vector field
    def vector_field(t, y, args):
        history = args['history']
        
        # Variable delay
        tau = 1.0 + 0.1 * t
        
        # Evaluate history
        val = history.evaluate(t - tau)
        
        return -val

    # 2. Initial History (t <= 0)
    def initial_history_fn(t):
        return jnp.array([1.0])

    # --- STEP 1: Solve [0, 20] ---
    print("\n--- Step 1: Solving t in [0, 20] ---")
    t0_1, t1_1 = 0.0, 20.0
    
    sol1 = ddeint(
        diffrax.ODETerm(vector_field),
        diffrax.Tsit5(),
        t0=t0_1, t1=t1_1,
        y0=initial_history_fn(t0_1),
        initial_history=initial_history_fn,
        dt0=0.01,
        max_steps=10000,
        history_capacity=1000, # Fixed buffer is fine for short window
        saveat=diffrax.SaveAt(ts=jnp.linspace(t0_1, t1_1, 200), dense=True) # Save for plotting + dense output
    )
    print(f"Step 1 finished. Final y(20) = {sol1.ys[-1]}")

    # --- STEP 2: Solve [20, 60] ---
    print("\n--- Step 2: Solving t in [20, 60] ---")
    # Wrap first solution as history
    # sol1.interpolation is the dense output from step 1
    # We need to bridge the gap:
    #   For t < 0: Use original initial_history_fn
    #   For 0 <= t <= 20: Use sol1.interpolation
    
    # The solver expects a callable "initial_history" for the start of the next solve.
    # We can create a composite function or just use the InterpolationHistory if 
    # the lookback never goes before t=0.
    
    # Check lookback at t=20: τ(20) = 1 + 2 = 3. Lookback to t=17. (Inside sol1)
    # Check lookback at t=60: τ(60) = 1 + 6 = 7. Lookback to t=53. (Inside sol2, so handled by current buffer)
    # Most distant lookback from sol2 start? 
    # At t=20, we need t=17.
    # So we strictly only need history from sol1, not before t=0.
    
    prev_history = InterpolationHistory(
        interpolation=sol1.interpolation,
        state_dim=1
    )
    
    # Define a new 'initial_history' callable for the next step works
    # This callable will be used by CompositeHistory inside ddeint(t < t0_2)
    def chain_history_fn(t):
        # We need to handle t < 0 if the delay reaches back that far?
        # At start t=20, delay is 3, lookback 17. Safe.
        # But let's be robust:
        return jax.lax.cond(
            t < 0,
            lambda: initial_history_fn(t),
            lambda: prev_history.evaluate(t)
        )
    
    # For neutral usage (derivatives), we can also define chain_history_dfn
    def chain_history_dfn(t):
         # Optional: if we support neutral, we'd need this too
         return jax.lax.cond(
            t < 0,
            lambda: jnp.zeros_like(initial_history_fn(t)), # derivative of constant 1.0 is 0
            lambda: prev_history.evaluate_derivative(t)
        )

    t0_2, t1_2 = 20.0, 60.0
    
    sol2 = ddeint(
        diffrax.ODETerm(vector_field),
        diffrax.Tsit5(),
        t0=t0_2, t1=t1_2,
        y0=sol1.ys[-1], # Start from end of previous
        initial_history=chain_history_fn,
        initial_history_derivative=chain_history_dfn,
        dt0=0.01,
        max_steps=10000,
        history_capacity=1000, # Reset buffer for new chunk
        saveat=diffrax.SaveAt(ts=jnp.linspace(t0_2, t1_2, 400), dense=True)
    )
    print(f"Step 2 finished. Final y(60) = {sol2.ys[-1]}")
    
    return sol1, sol2

if __name__ == "__main__":
    sol1, sol2 = variable_delay_chaining()
    
    # Plotting
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(12, 6))
    
    plt.plot(sol1.ts, sol1.ys, 'b-', label='Step 1 [0, 20]')
    plt.plot(sol2.ts, sol2.ys, 'g-', label='Step 2 [20, 60]')
    
    # Verify continuity
    plt.plot(sol1.ts[-1], sol1.ys[-1], 'ro', markersize=5, label='Stitch Point')
    
    plt.title(r"Variable Delay Chaining: $y'(t) = -y(t - (1 + 0.1t))$")
    plt.xlabel("Time")
    plt.ylabel("y(t)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("variable_delay_chain.png", dpi=150)
    print("Saved plot to variable_delay_chain.png")
