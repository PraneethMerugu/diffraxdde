"""
Example: Stiff DDE with Implicit Solver (WORKING SOLUTION)

This example demonstrates how to use implicit solvers for stiff DDEs
by using QR or SVD linear solvers to avoid the lineax LU bug.

This is the recommended approach for solving stiff DDEs.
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


def van_der_pol_with_delay():
    """
    Van der Pol oscillator with delay - a classic stiff system.
    
    Using the QR linear solver workaround for the lineax bug.
    """
    mu = 20.0    # Stiffness parameter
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
    
    # WORKAROUND: Use QR linear solver instead of default LU
    solver = diffrax.Kvaerno5(
        root_finder=optx.Newton(
            rtol=1e-5,
            atol=1e-7,
            linear_solver=lx.QR()  # This avoids the lineax bug!
        )
    )
    
    print("Solving Van der Pol DDE with Kvaerno5 + QR solver...")
    
    sol = ddeint(
        term,
        solver,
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
    
    print(f"  ✅ Success!")
    print(f"  Steps taken: {sol.stats['num_steps']}")
    print(f"  Accepted: {sol.stats['num_accepted_steps']}")
    print(f"  Rejected: {sol.stats['num_rejected_steps']}")
    
    # Analyze oscillations
    y1s = sol.ys[:, 0]
    transient_idx = 1000  # Skip transient
    
    variance = float(jnp.var(y1s[transient_idx:]))
    y1_range = float(jnp.max(y1s[transient_idx:]) - jnp.min(y1s[transient_idx:]))
    
    print(f"  Solution variance: {variance:.4f}")
    print(f"  Oscillation amplitude: {y1_range:.4f}")
    
    return sol


def stiff_relaxation_oscillator():
    """
    Stiff relaxation oscillator - demonstrates QR vs SVD.
    """
    lam = 200.0   # Stiffness >>1
    alpha = 0.3
    tau = 1.0
    
    def vector_field(t, y, args):
        history = args['history']
        y_delayed = history.evaluate(t - tau)
        return -lam * (y - jnp.sin(t)) + alpha * y_delayed
    
    term = diffrax.ODETerm(vector_field)
    y0 = jnp.array([0.0])
    
    print("\nComparing QR vs SVD linear solvers...")
    
    # Test with QR
    solver_qr = diffrax.Kvaerno5(
        root_finder=optx.Newton(rtol=1e-5, atol=1e-7, linear_solver=lx.QR())
    )
    
    print("\n  Testing QR solver...")
    sol_qr = ddeint(
        term, solver_qr,
        t0=0.0, t1=20.0, y0=y0,
        initial_history=lambda t: jnp.array([0.0]),
        dt0=0.01,
        stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 20, 1000)),
        max_steps=50000,
    )
    print(f"    QR:  {sol_qr.stats['num_steps']} steps")
    
    # Test with SVD
    solver_svd = diffrax.Kvaerno5(
        root_finder=optx.Newton(rtol=1e-5, atol=1e-7, linear_solver=lx.SVD())
    )
    
    print("  Testing SVD solver...")
    sol_svd = ddeint(
        term, solver_svd,
        t0=0.0, t1=20.0, y0=y0,
        initial_history=lambda t: jnp.array([0.0]),
        dt0=0.01,
        stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 20, 1000)),
        max_steps=50000,
    )
    print(f"    SVD: {sol_svd.stats['num_steps']} steps")
    
    return sol_qr, sol_svd


if __name__ == "__main__":
    print("=" * 70)
    print("Stiff DDE Examples with Implicit Solvers (WORKING SOLUTION)")
    print("=" * 70)
    print()
    print("NOTE: This example uses QR/SVD linear solvers to avoid the")
    print("      lineax LU bug. See IMPLICIT_SOLVER_NOTES.md for details.")
    print("=" * 70)
    
    # Example 1: Van der Pol
    vdp_sol = van_der_pol_with_delay()
    
    # Example 2: Compare solvers
    qr_sol, svd_sol = stiff_relaxation_oscillator()
    
    # Plotting
    if HAS_MATPLOTLIB:
        print("\nGenerating plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Van der Pol time series
        ax = axes[0, 0]
        transient_idx = 1000
        ax.plot(vdp_sol.ts[transient_idx:], vdp_sol.ys[transient_idx:, 0], 'b-', linewidth=0.8)
        ax.set_xlabel('Time')
        ax.set_ylabel('y(t)')
        ax.set_title('Van der Pol with Delay: Time Series')
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Van der Pol phase portrait
        ax = axes[0, 1]
        ax.plot(vdp_sol.ys[transient_idx:, 0], vdp_sol.ys[transient_idx:, 1], 
                'b-', linewidth=0.5, alpha=0.6)
        ax.set_xlabel('y(t)')
        ax.set_ylabel("y'(t)")
        ax.set_title('Van der Pol with Delay: Phase Portrait')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Relaxation oscillator comparison
        ax = axes[1, 0]
        ax.plot(qr_sol.ts, qr_sol.ys.flatten(), 'b-', linewidth=1.5, label='QR solver')
        ax.plot(svd_sol.ts, svd_sol.ys.flatten(), 'r--', linewidth=1, alpha=0.7, label='SVD solver')
        ax.plot(qr_sol.ts, jnp.sin(qr_sol.ts), 'k:', linewidth=1, alpha=0.5, label='sin(t)')
        ax.set_xlabel('Time')
        ax.set_ylabel('y(t)')
        ax.set_title('Stiff Relaxation: QR vs SVD')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Error comparison
        ax = axes[1, 1]
        error_qr = qr_sol.ys.flatten() - jnp.sin(qr_sol.ts)
        error_svd = svd_sol.ys.flatten() - jnp.sin(svd_sol.ts)
        ax.plot(qr_sol.ts, error_qr, 'b-', linewidth=1.5, label='QR error')
        ax.plot(svd_sol.ts, error_svd, 'r--', linewidth=1, alpha=0.7, label='SVD error')
        ax.set_xlabel('Time')
        ax.set_ylabel('Error from sin(t)')
        ax.set_title('Tracking Error Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('stiff_dde_working_solution.png', dpi=150, bbox_inches='tight')
        print("Saved plot to stiff_dde_working_solution.png")
    else:
        print("\nInstall matplotlib to generate plots")
    
    print("\n" + "=" * 70)
    print("Examples completed successfully!")
    print("\n" + "=" * 70)
    print("KEY TAKEAWAY:")
    print("  Use QR or SVD linear solvers to avoid the lineax LU bug:")
    print()
    print("  solver = diffrax.Kvaerno5(")
    print("      root_finder=optx.Newton(")
    print("          rtol=1e-5, atol=1e-7,")
    print("          linear_solver=lx.QR()  # or lx.SVD()")
    print("      )")
    print("  )")
    print("=" * 70)
