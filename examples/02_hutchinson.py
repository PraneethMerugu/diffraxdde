"""
Example 2: Logistic Delay Equation (Hutchinson's Equation)

A delay differential equation modeling population dynamics:

    y'(t) = r * y(t) * (1 - y(t-τ) / K)

Parameters:
- r: growth rate
- K: carrying capacity
- τ: maturation delay

This exhibits oscillatory behavior around the equilibrium K when rτ > π/2.

Reference: Hutchinson (1948), "Circular causal systems in ecology"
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


def hutchinson_equation(r=1.0, K=10.0, tau=2.0, y0_val=0.5):
    """
    Solve Hutchinson's delay logistic equation.
    
    Args:
        r: Growth rate
        K: Carrying capacity
        tau: Maturation delay
        y0_val: Initial population
    """
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return r * y * (1 - y_tau / K)
    
    y0 = jnp.array([y0_val])
    initial_history = lambda t: jnp.array([y0_val])
    
    term = diffrax.ODETerm(vector_field)
    ts = jnp.linspace(0, 50, 501)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=50.0, y0=y0,
        initial_history=initial_history,
        dt0=0.05,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=5000,
    )
    
    return sol.ts, sol.ys.flatten()


if __name__ == "__main__":
    print("Solving Hutchinson's delay logistic equation...")
    
    # Parameters that produce oscillations (rτ > π/2)
    r, K, tau = 1.0, 10.0, 2.0
    print(f"Parameters: r={r}, K={K}, τ={tau}")
    print(f"rτ = {r*tau:.2f} (oscillatory if > π/2 ≈ 1.57)")
    
    ts, ys = hutchinson_equation(r=r, K=K, tau=tau, y0_val=0.5)
    
    print(f"Solution range: [{float(ys.min()):.4f}, {float(ys.max()):.4f}]")
    print(f"Final value: y(50) = {float(ys[-1]):.4f}")
    print(f"Equilibrium (K): {K}")
    
    try:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Time series
        axes[0].plot(ts, ys, 'b-', linewidth=1.5)
        axes[0].axhline(y=K, color='r', linestyle='--', label=f'Equilibrium K={K}')
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('Population y(t)')
        axes[0].set_title("Hutchinson's Delay Logistic Equation")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Compare different delays
        delays = [0.5, 1.5, 2.5]
        for tau_val in delays:
            _, ys_tau = hutchinson_equation(r=r, K=K, tau=tau_val)
            axes[1].plot(ts, ys_tau, label=f'τ = {tau_val}', linewidth=1.5)
        
        axes[1].axhline(y=K, color='k', linestyle='--', alpha=0.5)
        axes[1].set_xlabel('Time')
        axes[1].set_ylabel('Population y(t)')
        axes[1].set_title('Effect of Delay on Population Dynamics')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('hutchinson.png', dpi=150)
        print("Saved plot to hutchinson.png")
    except Exception as e:
        print(f"Plotting skipped: {e}")
