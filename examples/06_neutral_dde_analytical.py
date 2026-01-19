"""
Example 6: Neutral DDE Analytical Verification

We solve a Neutral DDE constructed to have a specific analytical solution.

Equation:
    y'(t) = A * y(t) + B * y'(t - τ)

We want the solution y(t) = exp(k * t).
Substituting into the equation:
    k * exp(kt) = A * exp(kt) + B * k * exp(k(t - τ))
    k = A + B * k * exp(-kτ)

Let k = 1, τ = 1.
    1 = A + B * exp(-1)
    1 = A + B / e

Choose A = 0.5.
    1 = 0.5 + B / e  =>  0.5 = B / e  =>  B = 0.5 * e

So the equation is:
    y'(t) = 0.5 * y(t) + (0.5 * e) * y'(t - 1)

Analytical Solution: y(t) = e^t
History: y(t) = e^t for t <= 0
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

def solve_analytical_neutral_dde():
    print("Solving Neutral DDE with analytical solution y(t) = e^t")
    
    # Parameters
    tau = 1.0
    k = 1.0
    A = 0.5
    B = (k - A) / (k * jnp.exp(-k * tau)) # B = 0.5 * e
    
    print(f"Parameters: A={A}, B={B:.6f}, tau={tau}")
    
    # 1. Define vector field
    def vector_field(t, y, args):
        history = args['history']
        
        # y'(t) = A*y(t) + B*y'(t-tau)
        dy_delayed = history.evaluate_derivative(t - tau)
        
        return A * y + B * dy_delayed

    # 2. History functions
    # y(t) = e^(kt)
    def initial_history(t):
        return jnp.array([jnp.exp(k * t)])
        
    # y'(t) = k * e^(kt)
    def initial_history_derivative(t):
        return jnp.array([k * jnp.exp(k * t)])

    # 3. Solve
    t0 = 0.0
    t1 = 5.0
    y0 = initial_history(t0)
    
    # Using Tsit5 (Order 5/4)
    solver = diffrax.Tsit5()
    
    sol = ddeint(
        diffrax.ODETerm(vector_field),
        solver,
        t0=t0, t1=t1, 
        y0=y0,
        initial_history=initial_history,
        initial_history_derivative=initial_history_derivative,
        dt0=0.01,
        max_steps=10000,
        history_capacity=1000,
        saveat=diffrax.SaveAt(ts=jnp.linspace(t0, t1, 1000))
    )
    
    # 4. Compute Analysis
    ts = sol.ts
    ys_pred = sol.ys.flatten()
    ys_true = jnp.exp(k * ts)
    
    errors = jnp.abs(ys_pred - ys_true)
    max_error = jnp.max(errors)
    rel_error = max_error / jnp.max(jnp.abs(ys_true))
    
    print(f"Time steps: {len(ts)}")
    print(f"Max Absolute Error: {max_error:.2e}")
    print(f"Max Relative Error: {rel_error:.2e}")
    
    return ts, ys_pred, ys_true, errors, max_error, rel_error

if __name__ == "__main__":
    ts, ys_pred, ys_true, errors, max_error, rel_error = solve_analytical_neutral_dde()
    
    # Plotting
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Top Plot: Solution comparison
    # Plot analytical as a solid thick line
    ax1.plot(ts, ys_true, 'k-', label=r'Analytical $y(t) = e^t$', alpha=0.4, linewidth=5)
    
    # Plot numerical as points + thin line
    # Subsample points for clarity if too many
    step = max(1, len(ts) // 50)
    ax1.plot(ts[::step], ys_pred[::step], 'rx', label='Numerical (sampled)', markersize=6, alpha=0.8)
    ax1.plot(ts, ys_pred, 'r--', label='Numerical (interpolated)', linewidth=1.5, alpha=0.6)
    
    ax1.set_title(r"Neutral DDE Verification: $y'(t) = 0.5y(t) + 0.5e \cdot y'(t-1)$", fontsize=14)
    ax1.set_ylabel("$y(t)$", fontsize=12)
    ax1.legend(loc='upper left', fontsize=10, frameon=True)
    ax1.grid(True, alpha=0.3)
    
    # Bottom Plot: Error analysis
    ax2.plot(ts, errors, 'b-', linewidth=1.5)
    ax2.fill_between(ts, errors, alpha=0.1, color='b')
    ax2.set_title(f"Absolute Error (Max: {max_error:.2e}, Rel: {rel_error:.2e})", fontsize=12)
    ax2.set_xlabel("Time $t$", fontsize=12)
    ax2.set_ylabel(r"Error $|y_{pred} - y_{true}|$", fontsize=12)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig("neutral_analytical_test.png", dpi=150)
    print("Saved plot to neutral_analytical_test.png")
