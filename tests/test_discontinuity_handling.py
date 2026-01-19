

import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
from diffraxdde import RetardedWrapper, ddeint


def test_discontinuity_stepping():
    # Problem: y'(t) = y(t-1)
    # History: y(t) = 0 for t < 0, but y(0) = 1.
    # Actually, let's use a smoother history but a discontinious derivative at t=0.
    # History: y(t) = 1 for t <= 0.
    # Equation: y'(t) = -y(t-1) if t > 1 else 0
    # Let's just use: y'(t) = -y(t-1).
    # t <= 0: y(t) = 1.
    # t in [0, 1]: y'(t) = -y(t-1) = -1 => y(t) = 1 - t.
    # t in [1, 2]: y'(t) = -y(t-1) = -(1 - (t-1)) = t - 2.
    # At t=1: 
    #   Left limit y'(1-) = -1
    #   Right limit y'(1+) = 1 - 2 = -1.
    #   Derivative matches.
    #   y''(t) for t in [0,1] is 0.
    #   y''(t) for t in [1,2] is 1.
    #   Discontinuity in 2nd derivative at t=1.
    
    # Let's try to force a 1st derivative discontinuity.
    # y'(t) = y(t-1) + H(t-1) where H is Heaviside? No, standard DDE.
    # Let's use history y(t) = 1 if t >= -0.5 else 0. Discontinuous history!
    
    def history_fn(t):
        val = jnp.where(t >= -0.5, 1.0, 0.0)
        return jnp.array([val])
        
    def vector_field(t, y, args):
        hist = args['history']
        return hist.evaluate(t - 1.0) # y'(t) = y(t-1)
        
    # Discontinuity propagates:
    # Initial discontinuity at t = -0.5.
    # Propagates to t = -0.5 + 1.0 = 0.5.
    # At t=0.5, y(t-1) jumps from 0 to 1.
    # So y'(t) jumps from 0 to 1 at t=0.5.
    
    # We expect the solver to struggle or step over t=0.5 if not careful.
    
    step_ctrl = diffrax.PIDController(rtol=1e-5, atol=1e-5)
    
    sol = ddeint(
        diffrax.ODETerm(vector_field),
        diffrax.Tsit5(),
        t0=0.0,
        t1=2.0,
        y0=jnp.array([1.0]),
        initial_history=history_fn,
        dt0=0.01,
        constant_delays=(1.0,),
        jumps=[0.5, 1.5],
        stepsize_controller=step_ctrl,
        saveat=diffrax.SaveAt(steps=True)
    )
    
    print(f"Number of steps: {sol.stats['num_steps']}")
    print(f"Step times around t=0.5:")
    ts = sol.ts
    # filter ts around 0.5
    near_jump = ts[jnp.abs(ts - 0.5) < 0.1]
    for t in near_jump:
        print(f"  t = {t:.6f}")
        
    # Check if we hit exactly 0.5
    hit_exact = jnp.any(jnp.isclose(ts, 0.5, atol=1e-8))
    print(f"Hit exactly 0.5? {hit_exact}")

if __name__ == "__main__":
    test_discontinuity_stepping()
