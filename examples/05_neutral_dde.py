"""
Example 5: Neutral DDE

Solving a neutral delay differential equation (NDDE) where the derivative
y'(t) depends on past derivative values y'(t - τ).

Equation:
    y'(t) = -y(t) + 0.5 * y'(t - 1)

History:
    y(t) = cos(t) for t <= 0
    y'(t) = -sin(t) for t <= 0 (Analytical derivative)
"""

import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint

def neutral_dde_example():
    print("Solving Neutral DDE: y'(t) = -y(t) + 0.5 * y'(t - 1)")
    
    # 1. Define the vector field
    def vector_field(t, y, args):
        history = args['history']
        
        # We need y(t)
        # And we need y'(t - 1)
        # Note: In standard DDEs we only need y(t-tau). 
        # Here we also need the derivative of the history.
        
        tau = 1.0
        
        # Evaluate history derivative
        # The new API provides evaluate_derivative(t)
        dy_delayed = history.evaluate_derivative(t - tau)
        
        return -y + 0.5 * dy_delayed

    # 2. Define initial history and its derivative
    def initial_history(t):
        return jnp.array([jnp.cos(t)])
        
    def initial_history_derivative(t):
        return jnp.array([-jnp.sin(t)])

    # 3. Solve
    term = diffrax.ODETerm(vector_field)
    
    # Initial state at t=0
    y0 = initial_history(0.0)
    
    sol = ddeint(
        term, 
        diffrax.Tsit5(), 
        t0=0.0, 
        t1=20.0, 
        y0=y0,
        initial_history=initial_history,
        initial_history_derivative=initial_history_derivative, # Passing the analytical derivative
        dt0=0.01,
        max_steps=10000,
        history_capacity=2000,
        saveat=diffrax.SaveAt(ts=jnp.linspace(0.0, 20.0, 1000))
    )
    
    print(f"Solved! Steps taken: {sol.stats['num_steps']}")
    print(f"Final value y(20) = {sol.ys[-1]}")
    
    # 4. Check consistency
    # We can check if the solution satisfies the equation at the end
    t_end = 20.0
    y_end = sol.ys[-1]
    
    # To check derivative, we'd need to interpolate the solution. 
    # But let's just inspect the output for now.
    
    return sol.ts, sol.ys

if __name__ == "__main__":
    ts, ys = neutral_dde_example()
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(ts, ys, label='y(t)')
    plt.title("Neutral DDE: y'(t) = -y(t) + 0.5 * y'(t - 1)")
    plt.xlabel('Time t')
    plt.ylabel('y(t)')
    plt.grid(True)
    plt.legend()
    plt.savefig("neutral_dde.png")
    print("Plot saved to neutral_dde.png")
