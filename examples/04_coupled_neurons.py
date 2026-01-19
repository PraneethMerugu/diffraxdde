"""
Example 4: Two-Neuron Delay-Coupled System

A system of two coupled neurons with delayed feedback:

    x'(t) = -x(t) + tanh(a * y(t-τ))
    y'(t) = -y(t) + tanh(a * x(t-τ))

Parameters:
- a: coupling strength
- τ: signal transmission delay

This system can exhibit synchronization, phase-locking, and chaos.

Reference: Marcus & Westervelt (1989), "Stability of analog neural networks with delay"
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


def coupled_neurons(a=4.0, tau=1.0, x0=0.1, y0=0.2):
    """
    Solve the two-neuron delay-coupled system.
    
    Args:
        a: Coupling strength
        tau: Signal transmission delay
        x0, y0: Initial conditions
    """
    def vector_field(t, state, args):
        history = args['history']
        state_tau = history.evaluate(t - tau)
        
        x, y = state[0], state[1]
        x_tau, y_tau = state_tau[0], state_tau[1]
        
        dx = -x + jnp.tanh(a * y_tau)
        dy = -y + jnp.tanh(a * x_tau)
        
        return jnp.array([dx, dy])
    
    state0 = jnp.array([x0, y0])
    initial_history = lambda t: jnp.array([x0, y0])
    
    term = diffrax.ODETerm(vector_field)
    ts = jnp.linspace(0, 50, 1001)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=50.0, y0=state0,
        initial_history=initial_history,
        dt0=0.05,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=5000,
    )
    
    return sol.ts, sol.ys[:, 0], sol.ys[:, 1]


if __name__ == "__main__":
    print("Solving two-neuron delay-coupled system...")
    
    a, tau = 4.0, 1.0
    print(f"Parameters: a={a}, τ={tau}")
    
    ts, xs, ys = coupled_neurons(a=a, tau=tau, x0=0.1, y0=0.2)
    
    print(f"x range: [{float(xs.min()):.4f}, {float(xs.max()):.4f}]")
    print(f"y range: [{float(ys.min()):.4f}, {float(ys.max()):.4f}]")
    
    try:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Time series
        axes[0, 0].plot(ts, xs, 'b-', linewidth=1, label='x(t)')
        axes[0, 0].plot(ts, ys, 'r-', linewidth=1, label='y(t)')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Activity')
        axes[0, 0].set_title('Two-Neuron System: Time Series')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Phase portrait (x vs y)
        skip = 100
        axes[0, 1].plot(xs[skip:], ys[skip:], 'b-', linewidth=0.5, alpha=0.7)
        axes[0, 1].set_xlabel('x(t)')
        axes[0, 1].set_ylabel('y(t)')
        axes[0, 1].set_title('Phase Portrait: x(t) vs y(t)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Synchronization check: x(t) - y(t)
        diff = xs - ys
        axes[1, 0].plot(ts, diff, 'g-', linewidth=1)
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('x(t) - y(t)')
        axes[1, 0].set_title('Synchronization Error')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Different coupling strengths
        print("\nComputing solutions for different coupling strengths...")
        couplings = [2.0, 4.0, 6.0, 8.0]
        for a_val in couplings:
            ts_a, xs_a, ys_a = coupled_neurons(a=a_val, tau=tau)
            axes[1, 1].plot(ts_a, xs_a, linewidth=0.8, label=f'a={a_val}')
        
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('x(t)')
        axes[1, 1].set_title('Effect of Coupling Strength a')
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('coupled_neurons.png', dpi=150)
        print("Saved plot to coupled_neurons.png")
    except Exception as e:
        print(f"Plotting skipped: {e}")


# =============================================================================
# Bonus: Vmap over initial conditions
# =============================================================================

def parameter_sweep():
    """Demonstrate vmapping over parameters."""
    print("\n--- Parameter Sweep with Vmap ---")
    
    def final_state(a_val):
        _, xs, ys = coupled_neurons(a=a_val, tau=1.0)
        return jnp.array([xs[-1], ys[-1]])
    
    a_values = jnp.linspace(2.0, 8.0, 7)
    final_states = jax.vmap(final_state)(a_values)
    
    print("Coupling strength -> Final state [x, y]:")
    for a, state in zip(a_values, final_states):
        print(f"  a = {float(a):.1f}: [{float(state[0]):.4f}, {float(state[1]):.4f}]")


if __name__ == "__main__":
    parameter_sweep()
