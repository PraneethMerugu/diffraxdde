

import jax
import jax.numpy as jnp
import diffrax
import equinox as eqx
from diffraxdde import ddeint


def test_state_dependent_jump():
    # Problem: y'(t) = -y(t - tau(y))
    # tau(y) = 1.0 + 0.1 * y
    # History: y(t) = 1.0 for t <= 0
    # Discontinuity at t=0 (derivative discontinuity).
    # Next jump t1 satisfies: t1 - (1.0 + 0.1 * y(t1)) = 0 => t1 = 1.0 + 0.1 * y(t1).
    
    def tau(t, y):
        # y is shape (1,)
        return 1.0 + 0.1 * y[0]

    def vector_field(t, y, args):
        history = args['history']
        current_tau = tau(t, y)
        y_delayed = history.evaluate(t - current_tau)
        return -y_delayed

    def history_fn(t):
        return jnp.array([1.0])

    # Initial solve to find approx jump location manually? 
    # Or just run and check?
    
    sol = ddeint(
        diffrax.ODETerm(vector_field),
        diffrax.Tsit5(),
        t0=0.0,
        t1=2.0,
        y0=jnp.array([1.0]),
        initial_history=history_fn,
        dt0=0.01,
        state_dependent_delay=tau,
        initial_jump_t=0.0, # Tracking jump originating at 0.0
        max_steps=1000,
        saveat=diffrax.SaveAt(steps=True)
    )
    
    ts = sol.ts
    ys = sol.ys
    
    # Slice to valid steps based on non-inf ts
    mask = ts < jnp.inf
    valid_ts = ts[mask]
    valid_ys = ys[mask]
    
    # Also ensure we don't pick up trailing Infs/NaNs in ys if any
    mask_y = jnp.all(jnp.isfinite(valid_ys), axis=1)
    valid_ts = valid_ts[mask_y]
    valid_ys = valid_ys[mask_y]
    
    print(f"Valid steps: {len(valid_ts)}")
    
    # Calculate residuals for all steps
    def residual(t, y):
        # We want to find t such that t - tau(y) - 0.0 = 0
        return t - tau(t, y) - 0.0
        
    resvals = jax.vmap(residual)(valid_ts, valid_ys)
    
    # Find minimum absolute residual
    abs_res = jnp.abs(resvals)
    # Filter NaNs for valid min check
    valid_abs_res = jnp.where(jnp.isnan(abs_res), jnp.inf, abs_res)
    
    min_res = jnp.min(valid_abs_res)
    print(f"Minimum residual found: {min_res}")
    
    # Identify the time
    idx = jnp.argmin(abs_res)
    jump_t = valid_ts[idx]
    print(f"Jump time detected at: {jump_t}")
    print(f"Residual at jump: {resvals[idx]}")
    
    # Check if any step corresponds to t approx 1.1
    print(f"Steps around 1.1: {valid_ts[(valid_ts > 1.0) & (valid_ts < 1.2)]}")
    
    assert min_res < 1e-4, f"Did not land on state dependent jump! Min residual: {min_res}"
    print("Test passed!")

if __name__ == "__main__":
    test_state_dependent_jump()
