"""
Example 9: Stiff DDE with Implicit Runge-Kutta Solver

Demonstrates solving stiff delay differential equations using implicit solvers.
Stiffness arises from widely separated time scales in the dynamics.

When to use implicit solvers:
1. Widely separated time scales (fast/slow dynamics)
2. Stiff chemical kinetics with delays
3. Systems where explicit solvers require impractically small steps
"""

import jax
import jax.numpy as jnp
import diffrax
import optimistix as optx
import lineax as lx
import sys
import os

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

# Enable 64-bit precision for implicit solvers
jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint


def stiff_relaxation_oscillator():
    """
    Stiff relaxation oscillator with delayed feedback.
    
    y'(t) = -λ*(y(t) - sin(t)) + α*y(t-τ)
    
    The term -λ*(y - sin(t)) causes fast relaxation towards sin(t),
    creating stiffness when λ >> 1.
    """
    # Stiffness parameters
    lam = 200.0   # Fast relaxation (λ >> 1 creates stiffness)
    alpha = 0.3   # Delayed feedback strength
    tau = 1.0     # Delay
    
    def vector_field(t, y, args):
        history = args['history']
        y_delayed = history.evaluate(t - tau)
        
        # Fast relaxation term + delayed feedback
        return -lam * (y - jnp.sin(t)) + alpha * y_delayed
    
    term = diffrax.ODETerm(vector_field)
    y0 = jnp.array([0.0])
    
    print("Solving stiff DDE with Kvaerno5 (implicit)...")
    
    # Use implicit solver for stiff system
    sol_implicit = ddeint(
        term,
        diffrax.Kvaerno5(
            root_finder=optx.Newton(
                rtol=1e-5, atol=1e-7, linear_solver=lx.SVD()
            )
        ),  # 5th-order implicit RK (using SVD to avoid Lineax LU bug)
        t0=0.0,
        t1=20.0,
        y0=y0,
        initial_history=lambda t: jnp.array([0.0]),
        dt0=0.01,  # Initial step size
        stepsize_controller=diffrax.PIDController(
            rtol=1e-5,
            atol=1e-7,
            dtmin=1e-6,  # Minimum step size
            dtmax=0.5,   # Maximum step size
        ),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 20, 1000)),
        max_steps=50000,
    )
    
    print(f"  Steps taken: {sol_implicit.stats['num_steps']}")
    print(f"  Accepted: {sol_implicit.stats['num_accepted_steps']}")
    print(f"  Rejected: {sol_implicit.stats['num_rejected_steps']}")
    
    # Compare with explicit solver (for demonstration)
    print("\nSolving same problem with Tsit5 (explicit)...")
    
    sol_explicit = ddeint(
        term,
        diffrax.Tsit5(),  # 5th-order explicit Runge-Kutta
        t0=0.0,
        t1=20.0,
        y0=y0,
        initial_history=lambda t: jnp.array([0.0]),
        dt0=0.01,
        stepsize_controller=diffrax.PIDController(
            rtol=1e-5,
            atol=1e-7,
        ),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 20, 1000)),
        max_steps=50000,
    )
    
    print(f"  Steps taken: {sol_explicit.stats['num_steps']}")
    print(f"  Accepted: {sol_explicit.stats['num_accepted_steps']}")
    print(f"  Rejected: {sol_explicit.stats['num_rejected_steps']}")
    
    efficiency_ratio = sol_explicit.stats['num_steps'] / sol_implicit.stats['num_steps']
    print(f"\nExplicit/Implicit step ratio: {efficiency_ratio:.2f}x")
    print("(Higher ratio means implicit solver is more efficient)")
    
    return sol_implicit, sol_explicit


def van_der_pol_with_delay():
    """
    Van der Pol oscillator with delay (classic stiff system).
    
    Second-order equation:
    y''(t) = μ(1 - y²)y'(t) - y(t) + y(t-τ)
    
    Rewritten as first-order system:
    y1' = y2
    y2' = μ(1 - y1²)y2 - y1 + y1(t-τ)
    """
    mu = 20.0    # Stiffness parameter (μ >> 1 creates limit cycle)
    tau = 1.5    # Delay
    
    def vector_field(t, y, args):
        y1, y2 = y
        history = args['history']
        y1_delayed = history.evaluate(t - tau)[0]
        
        dy1 = y2
        dy2 = mu * (1 - y1**2) * y2 - y1 + y1_delayed
        
        return jnp.array([dy1, dy2])
    
    term = diffrax.ODETerm(vector_field)
    y0 = jnp.array([2.0, 0.0])
    
    print("\nSolving Van der Pol DDE with Kvaerno5...")
    
    sol = ddeint(
        term,
        diffrax.Kvaerno5(
            root_finder=optx.Newton(
                rtol=1e-5, atol=1e-7, linear_solver=lx.SVD()
            )
        ),
        t0=0.0,
        t1=100.0,
        y0=y0,
        initial_history=lambda t: jnp.array([2.0, 0.0]),
        dt0=0.01,
        stepsize_controller=diffrax.PIDController(
            rtol=1e-5,
            atol=1e-7,
        ),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 100, 2001)),
        max_steps=100000,
    )
    
    print(f"  Steps taken: {sol.stats['num_steps']}")
    
    # Analyze oscillations
    y1s = sol.ys[:, 0]
    transient_idx = 1000  # Skip transient
    
    variance = float(jnp.var(y1s[transient_idx:]))
    y1_range = float(jnp.max(y1s[transient_idx:]) - jnp.min(y1s[transient_idx:]))
    
    print(f"  Solution variance: {variance:.4f}")
    print(f"  Oscillation amplitude: {y1_range:.4f}")
    
    return sol


if __name__ == "__main__":
    print("=" * 70)
    print("Stiff DDE Examples with Implicit Solvers")
    print("=" * 70)
    
    # Example 1: Stiff relaxation oscillator
    sol_implicit, sol_explicit = stiff_relaxation_oscillator()
    
    # Example 2: Van der Pol with delay
    vdp_sol = van_der_pol_with_delay()
    
    # Plotting
    if HAS_MATPLOTLIB:
        print("\nGenerating plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Relaxation oscillator - solution comparison
        ax = axes[0, 0]
        ts_implicit = sol_implicit.ts
        ys_implicit = sol_implicit.ys.flatten()
        ys_explicit = sol_explicit.ys.flatten()
        
        ax.plot(ts_implicit, ys_implicit, 'b-', linewidth=1.5, label='Kvaerno5 (implicit)')
        ax.plot(ts_implicit, ys_explicit, 'r--', linewidth=1, alpha=0.7, label='Tsit5 (explicit)')
        ax.plot(ts_implicit, jnp.sin(ts_implicit), 'k:', linewidth=1, alpha=0.5, label='sin(t)')
        ax.set_xlabel('Time')
        ax.set_ylabel('y(t)')
        ax.set_title('Stiff Relaxation Oscillator: Solution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Relaxation oscillator - error from sin(t)
        ax = axes[0, 1]
        error_implicit = ys_implicit - jnp.sin(ts_implicit)
        error_explicit = ys_explicit - jnp.sin(ts_implicit)
        
        ax.plot(ts_implicit, error_implicit, 'b-', linewidth=1.5, label='Kvaerno5 error')
        ax.plot(ts_implicit, error_explicit, 'r--', linewidth=1, alpha=0.7, label='Tsit5 error')
        ax.set_xlabel('Time')
        ax.set_ylabel('y(t) - sin(t)')
        ax.set_title('Tracking Error')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Van der Pol - time series
        ax = axes[1, 0]
        vdp_ts = vdp_sol.ts
        vdp_y1 = vdp_sol.ys[:, 0]
        
        # Plot after transient
        transient_idx = 1000
        ax.plot(vdp_ts[transient_idx:], vdp_y1[transient_idx:], 'b-', linewidth=0.8)
        ax.set_xlabel('Time')
        ax.set_ylabel('y(t)')
        ax.set_title('Van der Pol with Delay: Time Series')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Van der Pol - phase portrait
        ax = axes[1, 1]
        vdp_y2 = vdp_sol.ys[:, 1]
        
        ax.plot(vdp_y1[transient_idx:], vdp_y2[transient_idx:], 'b-', linewidth=0.5, alpha=0.6)
        ax.set_xlabel('y(t)')
        ax.set_ylabel("y'(t)")
        ax.set_title('Van der Pol with Delay: Phase Portrait')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('stiff_dde_examples.png', dpi=150, bbox_inches='tight')
        print("Saved plot to stiff_dde_examples.png")
    else:
        print("\nInstall matplotlib to generate plots")
    
    print("\n" + "=" * 70)
    print("Examples completed!")
    print("\nKey takeaways:")
    print("1. Use Kvaerno5 for stiff DDEs with high-order accuracy")
    print("2. Enable 64-bit precision: jax.config.update('jax_enable_x64', True)")
    print("3. Start with small dt0 for stiff systems")
    print("4. Use tight tolerances (rtol=1e-5, atol=1e-7 or tighter)")
    print("=" * 70)
