"""
Example 3: Ikeda Delay Equation

A DDE from nonlinear optics that models a ring cavity:

    y'(t) = -γ * y(t) + β * sin(y(t-τ))

Parameters:
- γ: damping coefficient
- β: feedback strength  
- τ: round-trip delay time

For β/γ > 1 and sufficient τ, chaotic behavior appears.

Reference: Ikeda (1979), "Multiple-valued stationary state and its instability"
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


def ikeda_equation(gamma=1.0, beta=4.0, tau=2.0, y0_val=0.1):
    """
    Solve the Ikeda delay equation.
    
    Args:
        gamma: Damping coefficient
        beta: Feedback strength
        tau: Round-trip delay
        y0_val: Initial condition
    """
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return -gamma * y + beta * jnp.sin(y_tau)
    
    y0 = jnp.array([y0_val])
    initial_history = lambda t: jnp.array([y0_val])
    
    term = diffrax.ODETerm(vector_field)
    ts = jnp.linspace(0, 100, 2001)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=100.0, y0=y0,
        initial_history=initial_history,
        dt0=0.05,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=10000,
    )
    
    return sol.ts, sol.ys.flatten()


if __name__ == "__main__":
    print("Solving Ikeda delay equation...")
    
    gamma, beta, tau = 1.0, 4.0, 2.0
    print(f"Parameters: γ={gamma}, β={beta}, τ={tau}")
    print(f"β/γ = {beta/gamma:.2f} (chaotic for β/γ > 1 with sufficient τ)")
    
    ts, ys = ikeda_equation(gamma=gamma, beta=beta, tau=tau)
    
    print(f"Solution range: [{float(ys.min()):.4f}, {float(ys.max()):.4f}]")
    print(f"Final value: y(100) = {float(ys[-1]):.4f}")
    
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Time series
        axes[0, 0].plot(ts, ys, 'b-', linewidth=0.5)
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('y(t)')
        axes[0, 0].set_title('Ikeda Equation: Time Series')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Phase portrait
        tau_steps = int(tau / 0.05)
        skip = 200  # Skip transient
        y_delayed = ys[skip:-tau_steps]
        y_current = ys[skip + tau_steps:]
        axes[0, 1].plot(y_delayed, y_current, 'b-', linewidth=0.3, alpha=0.5)
        axes[0, 1].set_xlabel('y(t - τ)')
        axes[0, 1].set_ylabel('y(t)')
        axes[0, 1].set_title('Ikeda Equation: Phase Portrait')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Bifurcation: varying beta
        print("\nComputing bifurcation diagram (varying β)...")
        betas = [2.0, 3.0, 4.0, 5.0]
        for beta_val in betas:
            _, ys_b = ikeda_equation(gamma=gamma, beta=beta_val, tau=tau)
            axes[1, 0].plot(ts[800:], ys_b[800:], linewidth=0.5, label=f'β={beta_val}')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('y(t)')
        axes[1, 0].set_title('Effect of Feedback Strength β')
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Bifurcation: varying tau
        print("Computing bifurcation diagram (varying τ)...")
        taus = [1.0, 2.0, 3.0, 4.0]
        for tau_val in taus:
            _, ys_t = ikeda_equation(gamma=gamma, beta=beta, tau=tau_val)
            axes[1, 1].plot(ts[400:], ys_t[400:], linewidth=0.5, label=f'τ={tau_val}')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('y(t)')
        axes[1, 1].set_title('Effect of Delay τ')
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ikeda.png', dpi=150)
        print("Saved plot to ikeda.png")
    except Exception as e:
        print(f"Plotting skipped: {e}")
