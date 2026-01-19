
import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
import sys
import os

# Enable x64 (optional but good for precision)
jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import paged_ddeint

def paged_solver_demo():
    print("DEMO: High-Level Paged DDE Solver (paged_ddeint)")
    print("Solving y'(t) = -y(t-1) over [0, 50] in separate chunks.")
    
    # 1. Define Problem
    tau = 1.0
    def vector_field(t, y, args):
        history = args['history']
        return -history.evaluate(t - tau)

    term = diffrax.ODETerm(vector_field)
    
    # 2. Solve with paged_ddeint
    # We solve in chunks of size 1.0 (matching delay)
    chunk_size = 1.0
    
    # NOTE: max_delay must be <= chunk_size for this implementation!
    
    @jax.jit
    def solve():
        return paged_ddeint(
            terms=term,
            solver=diffrax.Tsit5(),
            t0=0.0,
            t1=50.0,
            y0=jnp.array([1.0]), # Flat array
            initial_history=lambda t: jnp.array([1.0]),
            chunk_size=chunk_size,
            dt0=0.01,
            max_steps_per_chunk=1000,
            num_chunks=50, # Required for JIT
        )

    print("JIT compiling and running...")
    paged_sol = solve()
    print("Done!")
    
    # 3. Analyze Results
    print(f"Total Chunks: {paged_sol.interpolation.num_chunks}")
    
    # Evaluate at various points
    test_times = jnp.linspace(0, 50, 500)
    ys = jax.vmap(paged_sol.interpolation.evaluate)(test_times)
    
    # Verify continuity
    print(f"Final Value: {ys[-1]}")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(test_times, ys, label="Paged Solution")
    plt.title("Paged Solver Result: y'(t) = -y(t-1)")
    plt.xlabel("Time")
    plt.ylabel("y")
    plt.grid(True)
    plt.savefig("paged_solver_demo.png")
    print("Saved plot to paged_solver_demo.png")
    
    return paged_sol

if __name__ == "__main__":
    paged_solver_demo()
