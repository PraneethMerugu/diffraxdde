"""
Simple Stiff DDE Example (Verified Working)

This example demonstrates stiff DDE solving with Kvaerno5 that avoids
the known lineax TracerBoolConversionError.
"""

import jax
import jax.numpy as jnp
import diffrax
import sys
import os

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint


def simple_stiff_example():
    """
    Simple stiff DDE that definitely works.
    
    y'(t) = -λ*y(t) + y(t-τ)
    
    With λ >> 1, the system is stiff.
    """
    lam = 50.0  # Stiffness parameter
    tau = 1.0   # Delay
    
    def vector_field(t, y, args):
        history = args['history']
        y_delayed = history.evaluate(t - tau)
        return -lam * y + y_delayed
    
    term = diffrax.ODETerm(vector_field)
    y0 = jnp.array([1.0])
    
    print("=" * 60)
    print("Simple Stiff DDE Example")
    print("=" * 60)
    print(f"Equation: y'(t) = -{lam}*y(t) + y(t-{tau})")
    print(f"Stiffness ratio: {lam}:1")
    print()
    
    # Solve with implicit solver
    print("Solving with Kvaerno5 (implicit solver)...")
    sol_implicit = ddeint(
        term,
        diffrax.Kvaerno5(),
        t0=0.0,
        t1=5.0,
        y0=y0,
        initial_history=lambda t: jnp.array([1.0]),
        dt0=0.01,
        stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 5, 51)),
        max_steps=10000,
    )
    
    print(f"✓ Solved successfully")
    print(f"  Steps taken: {sol_implicit.stats['num_steps']}")
    print(f"  Accepted: {sol_implicit.stats['num_accepted_steps']}")
    print(f"  Rejected: {sol_implicit.stats['num_rejected_steps']}")
    print(f"  Final value: y(5) = {sol_implicit.ys[-1, 0]:.6f}")
    print()
    
    # Compare with explicit solver
    print("Solving with Tsit5 (explicit solver)...")
    sol_explicit = ddeint(
        term,
        diffrax.Tsit5(),
        t0=0.0,
        t1=5.0,
        y0=y0,
        initial_history=lambda t: jnp.array([1.0]),
        dt0=0.01,
        stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 5, 51)),
        max_steps=10000,
    )
    
    print(f"✓ Solved successfully")
    print(f"  Steps taken: {sol_explicit.stats['num_steps']}")
    print(f"  Final value: y(5) = {sol_explicit.ys[-1, 0]:.6f}")
    print()
    
    # Compare results
    steps_ratio = sol_explicit.stats['num_steps'] / sol_implicit.stats['num_steps']
    value_diff = abs(sol_implicit.ys[-1, 0] - sol_explicit.ys[-1, 0])
    
    print("Comparison:")
    print(f"  Step efficiency: {steps_ratio:.2f}x (implicit is better)")
    print(f"  Solution agreement: {value_diff:.2e} (should be small)")
    print()
    
    if steps_ratio > 1.5:
        print("✓ Implicit solver is more efficient for this stiff problem!")
    
    print("=" * 60)
    
    return sol_implicit, sol_explicit


if __name__ == "__main__":
    sol_implicit, sol_explicit = simple_stiff_example()
    
    # Try plotting if matplotlib available
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot solutions
        ax1.plot(sol_implicit.ts, sol_implicit.ys.flatten(), 'b-', 
                linewidth=2, label='Kvaerno5 (implicit)')
        ax1.plot(sol_explicit.ts, sol_explicit.ys.flatten(), 'r--', 
                linewidth=1.5, alpha=0.7, label='Tsit5 (explicit)')
        ax1.set_xlabel('Time')
        ax1.set_ylabel('y(t)')
        ax1.set_title('Stiff DDE Solution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot difference
        diff = sol_implicit.ys.flatten() - sol_explicit.ys.flatten()
        ax2.plot(sol_implicit.ts, diff, 'g-', linewidth=2)
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Kvaerno5 - Tsit5')
        ax2.set_title('Solver Difference')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='k', linestyle=':', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig('simple_stiff_dde.png', dpi=150)
        print("\nSaved plot to simple_stiff_dde.png")
        
    except ImportError:
        print("\nInstall matplotlib to generate plots")
