
import jax
import jax.numpy as jnp
import diffrax
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from diffraxdde import DenseHistory

def test_pytree_dense_history():
    print("Testing DenseHistory with PyTree state...")
    
    # Define a PyTree state: a dictionary
    y0 = {
        'pos': jnp.array([1.0]),
        'vel': jnp.array([0.0])
    }
    
    # Create valid dense_info for this PyTree
    # Note: If DenseHistory expects arrays, this should fail when we try to update
    dense_info = {
        'y0': y0,
        'y1': y0,  # Just dummy
        'k': jax.tree.map(lambda x: jnp.zeros((7, *x.shape)), y0) # PyTree of k values
    }
    
    try:
        # We might need to flatten it manually if DenseHistory demands it, 
        # but let's see what happens if we pass the PyTree directly as typical in JAX/Diffrax.
        
        # We need to know the flattened size for state_dim if DenseHistory requires it.
        flat, treedef = jax.tree.flatten(y0)
        state_dim = sum(leaf.size for leaf in flat)
        print(f"Computed state_dim: {state_dim}")
        
        history = DenseHistory.create(capacity=10, state_dim=state_dim, num_stages=7)
        
        # This update call is expected to fail if DenseHistory doesn't handle PyTrees
        history = history.update(
            t0=jnp.array(0.0),
            t1=jnp.array(0.1),
            dense_info=dense_info
        )
        print("Update successful (Unexpected if logic is purely array-based)")
        
        # Try evaluation
        y_out = history.evaluate(jnp.array(0.05))
        print("Evaluate result type:", type(y_out))
        print("Evaluate result:", y_out)
        
    except Exception as e:
        print(f"\nCaught expected exception:\n{type(e).__name__}: {e}")
        # traceback.print_exc()

if __name__ == "__main__":
    test_pytree_dense_history()
