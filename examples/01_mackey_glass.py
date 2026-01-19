"""
Example 1: Mackey-Glass Equation

The Mackey-Glass equation is a classic DDE that exhibits chaotic behavior:

    y'(t) = β * y(t-τ) / (1 + y(t-τ)^n) - γ * y(t)

With parameters β=0.2, γ=0.1, τ=17, n=10, this produces chaotic dynamics.

Reference: Mackey & Glass (1977), "Oscillation and chaos in physiological control systems"
"""

import jax
import jax.numpy as jnp
import diffrax
import sys
import os

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint


def mackey_glass():
    """Solve the Mackey-Glass equation."""
    # Parameters
    beta = 0.2
    gamma = 0.1
    tau = 17.0
    n = 10.0
    
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return beta * y_tau / (1 + y_tau**n) - gamma * y
    
    # Initial condition and history
    y0 = jnp.array([0.5])
    initial_history = lambda t: jnp.array([0.5])
    
    # Solve
    term = diffrax.ODETerm(vector_field)
    ts = jnp.linspace(0, 500, 5001)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=500.0, y0=y0,
        initial_history=initial_history,
        dt0=0.1,
        history_capacity=3000,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=50000,
    )
    
    return sol.ts, sol.ys.flatten()


if __name__ == "__main__":
    print("Solving Mackey-Glass equation...")
    ts, ys = mackey_glass()
    
    print(f"Solution range: [{float(ys.min()):.4f}, {float(ys.max()):.4f}]")
    print(f"Final value: y(500) = {float(ys[-1]):.4f}")
    
    # Skip transient (first 200 time units)
    transient_idx = jnp.searchsorted(ts, 200)
    variance = float(jnp.var(ys[transient_idx:]))
    print(f"Variance after transient: {variance:.4f}")
    
    # Plot if matplotlib available
    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Time series
        axes[0].plot(ts[transient_idx:], ys[transient_idx:], 'b-', linewidth=0.5)
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('y(t)')
        axes[0].set_title('Mackey-Glass Equation: Time Series')
        axes[0].grid(True, alpha=0.3)
        
        # Phase portrait (y(t) vs y(t-τ))
        tau_steps = int(17 / 0.1)  # τ = 17, dt = 0.1
        y_delayed = ys[transient_idx:-tau_steps]
        y_current = ys[transient_idx + tau_steps:]
        axes[1].plot(y_delayed, y_current, 'b-', linewidth=0.3, alpha=0.5)
        axes[1].set_xlabel('y(t - τ)')
        axes[1].set_ylabel('y(t)')
        axes[1].set_title('Mackey-Glass Equation: Phase Portrait')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('mackey_glass.png', dpi=150)
        print("Saved plot to mackey_glass.png")
    else:
        print("Install matplotlib to generate plots")

