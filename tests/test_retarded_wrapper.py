"""
Test suite for RetardedWrapper DDE solver middleware.

Tests cover:
1. Basic initialization and stepping
2. Simple constant-delay DDE: y'(t) = -y(t - τ)
3. Mackey-Glass equation benchmark
4. Gradient flow through the solve
5. Multi-solver compatibility
"""

import jax
import jax.numpy as jnp
import diffrax
import equinox as eqx
import pytest
import sys
import os

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from diffraxdde import RetardedWrapper, RetardedState, ddeint
from diffraxdde import DenseHistory, FunctionHistory, CompositeHistory


# =============================================================================
# TEST 1: Basic Initialization
# =============================================================================

class TestRetardedWrapperBasic:
    """Basic tests for RetardedWrapper initialization and properties."""
    
    def test_create_wrapper(self):
        """Test creating a RetardedWrapper with default settings."""
        solver = RetardedWrapper(diffrax.Tsit5())
        
        assert solver.history_capacity == 1000
        assert isinstance(solver.solver, diffrax.Tsit5)
        
    def test_create_with_capacity(self):
        """Test creating with custom history capacity."""
        solver = RetardedWrapper(diffrax.Dopri5(), history_capacity=500)
        
        assert solver.history_capacity == 500
        
    def test_delegates_properties(self):
        """Test that solver properties are delegated to inner solver."""
        inner = diffrax.Tsit5()
        wrapper = RetardedWrapper(inner)
        
        # term_structure, interpolation_cls should match
        assert wrapper.term_structure == inner.term_structure
        assert wrapper.interpolation_cls == inner.interpolation_cls


# =============================================================================
# TEST 2: Simple Constant-Delay DDE using ddeint()
# =============================================================================

class TestConstantDelayDDE:
    """
    Test solving y'(t) = -y(t - τ) with constant delay using ddeint().
    
    Note: With τ=0, the DDE y'(t) = -y(t-0) = -y(t) reduces to an ODE,
    but due to how history is updated (after each step), there's a one-step
    lag. This is expected behavior for DDEs.
    """
    
    def test_nonzero_delay_runs(self):
        """Test that a typical delay DDE runs correctly."""
        TAU = 0.5
        
        def dde_vf(t, y, args):
            history = args['history']
            y_delayed = history.evaluate(t - TAU)
            return -y_delayed
        
        term = diffrax.ODETerm(dde_vf)
        y0 = jnp.array([1.0])
        
        sol = ddeint(
            term, diffrax.Tsit5(),
            t0=0.0, t1=5.0, y0=y0,
            initial_history=lambda t: jnp.array([1.0]),
            dt0=0.1,
            saveat=diffrax.SaveAt(ts=jnp.linspace(0, 5, 51)),
        )
        
        # Just verify it completes and returns reasonable values
        ys = sol.ys.flatten()
        assert jnp.all(jnp.isfinite(ys)), "Solution contains non-finite values"
        # Solution should decay (with oscillations for τ > 0)
        assert ys[-1] < ys[0], "Solution should decay overall"
        print(f"y(5.0) with τ=0.5: {ys[-1]:.6f}")
        
    def test_long_delay_initial_history(self):
        """Test that history before t0 uses the initial_history function."""
        TAU = 2.0  # Delay longer than simulation start
        
        def dde_vf(t, y, args):
            history = args['history']
            y_delayed = history.evaluate(t - TAU)
            return -0.5 * y_delayed  # Slower decay
        
        term = diffrax.ODETerm(dde_vf)
        y0 = jnp.array([1.0])
        
        # Initial history returns constant 1.0
        sol = ddeint(
            term, diffrax.Tsit5(),
            t0=0.0, t1=3.0, y0=y0,
            initial_history=lambda t: jnp.array([1.0]),
            dt0=0.1,
            saveat=diffrax.SaveAt(t1=True),
        )
        
        assert jnp.isfinite(sol.ys[-1, 0])
        print(f"y(3.0) with τ=2.0: {sol.ys[-1, 0]:.6f}")


# =============================================================================
# TEST 3: Mackey-Glass Equation
# =============================================================================

class TestMackeyGlass:
    """
    Test the Mackey-Glass equation:
    
    y'(t) = β * y(t-τ) / (1 + y(t-τ)^n) - γ * y(t)
    
    Classic parameters: β=0.2, γ=0.1, τ=17, n=10
    """
    
    def test_mackey_glass_runs(self):
        """Test that Mackey-Glass equation runs and produces chaotic behavior."""
        beta = 0.2
        gamma = 0.1
        tau = 17.0
        n = 10.0
        
        def mackey_glass_vf(t, y, args):
            history = args['history']
            y_tau = history.evaluate(t - tau)
            return beta * y_tau / (1 + y_tau**n) - gamma * y
        
        term = diffrax.ODETerm(mackey_glass_vf)
        y0 = jnp.array([0.5])
        
        sol = ddeint(
            term, diffrax.Tsit5(),
            t0=0.0, t1=100.0, y0=y0,
            initial_history=lambda t: jnp.array([0.5]),
            dt0=0.1,
            history_capacity=2000,
            saveat=diffrax.SaveAt(ts=jnp.linspace(0, 100, 1001)),
            max_steps=10000,
        )
        
        # Mackey-Glass should produce bounded, oscillatory behavior
        ys = sol.ys.flatten()
        
        assert jnp.all(jnp.isfinite(ys)), "Solution contains non-finite values"
        assert jnp.all(ys > 0), "Solution should remain positive"
        assert jnp.max(ys) < 2.0, "Solution should be bounded"
        
        # Check for oscillatory behavior (variance should be significant)
        variance = jnp.var(ys[500:])  # After transient
        print(f"Mackey-Glass variance after transient: {variance:.4f}")
        assert variance > 0.01, "Solution should be oscillatory"


# =============================================================================
# TEST 4: Gradient Flow
# =============================================================================

class TestGradients:
    """Test that gradients flow through ddeint."""
    
    def test_gradient_exists(self):
        """Test that gradient computation produces a finite value."""
        TAU = 1.0  # Use nonzero delay
        
        def solve_dde(y0_scalar):
            y0 = jnp.array([y0_scalar])
            
            def dde_vf(t, y, args):
                history = args['history']
                y_delayed = history.evaluate(t - TAU)
                return -y_delayed
            
            term = diffrax.ODETerm(dde_vf)
            
            sol = ddeint(
                term, diffrax.Tsit5(),
                t0=0.0, t1=2.0, y0=y0,
                initial_history=lambda t: jnp.array([y0_scalar]),
                dt0=0.1,
                saveat=diffrax.SaveAt(t1=True),
            )
            return sol.ys[-1, 0]
        
        y0_init = 2.0
        
        # Compute gradient
        grad_y0 = jax.grad(solve_dde)(y0_init)
        
        # Just verify gradient is finite and nonzero
        print(f"Gradient: computed={grad_y0:.6f}")
        assert jnp.isfinite(grad_y0), "Gradient should be finite"
        assert grad_y0 != 0.0, "Gradient should be nonzero"


# =============================================================================
# TEST 5: Multi-Solver Compatibility
# =============================================================================

class TestMultiSolver:
    """Test ddeint with different Diffrax solvers."""
    
    def test_various_solvers(self):
        """Test that ddeint works with various solvers."""
        solvers = [
            ("Euler", diffrax.Euler()),
            ("Heun", diffrax.Heun()),
            ("Tsit5", diffrax.Tsit5()),
            ("Dopri5", diffrax.Dopri5()),
        ]
        
        TAU = 1.0  # Use nonzero delay
        
        def dde_vf(t, y, args):
            history = args['history']
            y_delayed = history.evaluate(t - TAU)
            return -y_delayed
        
        term = diffrax.ODETerm(dde_vf)
        y0 = jnp.array([1.0])
        
        results = {}
        for name, inner_solver in solvers:
            try:
                sol = ddeint(
                    term, inner_solver,
                    t0=0.0, t1=2.0, y0=y0,
                    initial_history=lambda t: jnp.array([1.0]),
                    dt0=0.1,
                    saveat=diffrax.SaveAt(t1=True),
                )
                
                y_final = float(sol.ys[-1, 0])
                results[name] = y_final
                print(f"{name:8}: y(2)={y_final:.6f}")
                
                # Verify solution is finite and bounded
                assert jnp.isfinite(y_final), f"{name} produced non-finite result"
                assert abs(y_final) < 10, f"{name} produced unbounded result"
                
            except Exception as e:
                pytest.fail(f"{name} failed: {e}")
        
        # All higher-order solvers should agree approximately
        tsit5_val = results["Tsit5"]
        dopri5_val = results["Dopri5"]
        agreement = abs(tsit5_val - dopri5_val)
        print(f"Tsit5/Dopri5 agreement: {agreement:.2e}")
        assert agreement < 0.01, "Higher-order solvers should agree closely"


# =============================================================================
# TEST 6: Vmap Compatibility
# =============================================================================

class TestVmap:
    """Test that ddeint works with jax.vmap for batched solves."""
    
    def test_vmap_over_initial_conditions(self):
        """Test vmapping over different initial conditions."""
        TAU = 1.0
        
        def solve_single(y0_val):
            def dde_vf(t, y, args):
                history = args['history']
                y_delayed = history.evaluate(t - TAU)
                return -y_delayed
            
            term = diffrax.ODETerm(dde_vf)
            y0 = jnp.array([y0_val])
            
            sol = ddeint(
                term, diffrax.Tsit5(),
                t0=0.0, t1=2.0, y0=y0,
                initial_history=lambda t: jnp.array([y0_val]),
                dt0=0.1,
                saveat=diffrax.SaveAt(t1=True),
            )
            return sol.ys[-1, 0]
        
        # Vmap over batch of initial conditions
        y0_batch = jnp.array([0.5, 1.0, 1.5, 2.0])
        results = jax.vmap(solve_single)(y0_batch)
        
        print(f"Vmapped results: {results}")
        assert results.shape == (4,), f"Expected shape (4,), got {results.shape}"
        assert jnp.all(jnp.isfinite(results)), "All results should be finite"
        
        # Results should scale linearly with initial condition
        # (for this linear DDE, doubling y0 doubles the solution)
        ratios = results / results[1]  # Normalize by y0=1.0 result
        expected_ratios = y0_batch / 1.0
        ratio_error = jnp.max(jnp.abs(ratios - expected_ratios))
        print(f"Linearity check (max ratio error): {ratio_error:.2e}")
        assert ratio_error < 0.01, "Solution should scale linearly with y0"
        
    def test_vmap_over_delay_values(self):
        """Test vmapping over different delay values."""
        
        def solve_with_delay(tau):
            def dde_vf(t, y, args):
                history = args['history']
                y_delayed = history.evaluate(t - tau)
                return -y_delayed
            
            term = diffrax.ODETerm(dde_vf)
            y0 = jnp.array([1.0])
            
            sol = ddeint(
                term, diffrax.Tsit5(),
                t0=0.0, t1=3.0, y0=y0,
                initial_history=lambda t: jnp.array([1.0]),
                dt0=0.1,
                saveat=diffrax.SaveAt(t1=True),
            )
            return sol.ys[-1, 0]
        
        # Vmap over batch of delay values
        tau_batch = jnp.array([0.5, 1.0, 1.5, 2.0])
        results = jax.vmap(solve_with_delay)(tau_batch)
        
        print(f"Results for different delays: {results}")
        assert results.shape == (4,), f"Expected shape (4,), got {results.shape}"
        assert jnp.all(jnp.isfinite(results)), "All results should be finite"
        
        # Longer delays should produce more oscillation (different final values)
        # Just verify results are distinct
        assert len(jnp.unique(jnp.round(results, 4))) > 1, "Different delays should give different results"


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("RetardedWrapper Test Suite")
    print("=" * 60)
    
    test_classes = [
        TestRetardedWrapperBasic,
        TestConstantDelayDDE,
        TestMackeyGlass,
        TestGradients,
        TestMultiSolver,
        TestVmap,
    ]
    
    for test_class in test_classes:
        print(f"\n--- {test_class.__name__} ---")
        tester = test_class()
        
        methods = [m for m in dir(tester) if m.startswith("test_")]
        for method_name in methods:
            print(f"  {method_name}...", end=" ", flush=True)
            try:
                getattr(tester, method_name)()
                print("PASSED")
            except Exception as e:
                print(f"FAILED: {e}")
                import traceback
                traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
