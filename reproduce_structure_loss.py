
import jax
import jax.numpy as jnp
import diffrax
from solver.retarded_wrapper import ddeint

def reproduction():
    # Define a simple DDE with a PyTree state (tuple of two arrays)
    # y = (u, v)
    # u' = -v(t-1)
    # v' = u(t-1)
    
    def dde_vf(t, y, args):
        u, v = y
        history = args['history']
        
        # Evaluate delayed state
        # Expected: y_delayed is a tuple (u_delayed, v_delayed)
        # Suspected Actual: y_delayed is a flat array
        y_delayed = history.evaluate(t - 1.0)
        
        print(f"Time: {t}")
        print(f"Current y type: {type(y)}")
        print(f"Delayed y type: {type(y_delayed)}")
        print(f"Delayed y shape: {jnp.shape(y_delayed)}")
        
        # If flat, this unpacking will fail or be nonsensical
        try:
            u_lag, v_lag = y_delayed
            du = -v_lag
            dv = u_lag
        except Exception as e:
            print(f"Failed to unpack y_delayed: {e}")
            # Fallback for the sake of the solver running (manual manual unflattening)
            # Assuming it's linear layout u then v
            flat = y_delayed
            u_lag = flat[0]
            v_lag = flat[1]
            du = -v_lag
            dv = u_lag
            
        return (du, dv)

    y0 = (jnp.array(1.0), jnp.array(0.0))
    
    def initial_history(t):
        return (jnp.array(1.0), jnp.array(0.0))

    term = diffrax.ODETerm(dde_vf)
    solver = diffrax.Tsit5()
    
    try:
        sol = ddeint(
            terms=term,
            solver=solver,
            t0=0.0,
            t1=0.2, # Short run just to trigger step
            y0=y0,
            initial_history=initial_history,
            dt0=0.1
        )
        print("Solver finished successfully")
    except Exception as e:
        print(f"Solver crashed: {e}")

if __name__ == "__main__":
    reproduction()
