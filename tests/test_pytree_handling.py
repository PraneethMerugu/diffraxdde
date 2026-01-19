"""
Atomic tests for PyTree handling in DiffraxDDE.

Tests verify that DenseHistory and RetardedWrapper correctly handle:
- Dictionary states
- Tuple states  
- Nested PyTree structures
"""

import jax
import jax.numpy as jnp
import diffrax
import sys
import os

# Enable 64-bit for accuracy
jax.config.update("jax_enable_x64", True)

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from diffraxdde import DenseHistory, CompositeHistory, FunctionHistory

def test_dense_history_dict_state():
    """Test DenseHistory with dictionary state."""
    print("Test DenseHistory with dictionary state...")
    
    # Create sample PyTree state
    y0 = {
        'pos': jnp.array([1.0, 2.0]),
        'vel': jnp.array([0.5])
    }
    
    # Create history
    history = DenseHistory.create(capacity=10, y0=y0)
    
    # Verify dimensions
    assert history.state_dim == 3, f"Expected state_dim=3, got {history.state_dim}"
    assert history.treedef is not None, "treedef should not be None"
    assert history.leaf_shapes == ((2,), (1,)), f"Expected leaf_shapes=((2,), (1,)), got {history.leaf_shapes}"
    
    # Create dense_info (simulated from solver)
    # For testing, we'll manually create the structure
    dense_info = {
        'y0': {'pos': jnp.array([1.0, 2.0]), 'vel': jnp.array([0.5])},
        'y1': {'pos': jnp.array([2.0, 3.0]), 'vel': jnp.array([1.0])},
        'k': {
            'pos': jnp.array([[0.1, 0.2]] * 7),  # 7 stages
            'vel': jnp.array([[0.05]] * 7)
        }
    }
    
    # Update history
    history = history.update(t0=jnp.array(0.0), t1=jnp.array(1.0), dense_info=dense_info)
    
    assert history.total_steps == 1, f"Expected 1 step, got {history.total_steps}"
    
    # Evaluate - should return a PyTree
    y_out = history.evaluate(jnp.array(0.5))
    
    assert isinstance(y_out, dict), f"Expected dict, got {type(y_out)}"
    assert 'pos' in y_out and 'vel' in y_out, "Output should have 'pos' and 'vel' keys"
    assert y_out['pos'].shape == (2,), f"Expected pos shape (2,), got {y_out['pos'].shape}"
    assert y_out['vel'].shape == (1,), f"Expected vel shape (1,), got {y_out['vel'].shape}"
    
    print("✓ Dictionary state test passed!")
    print("✓ Dictionary state test passed!")
    
def test_dense_history_tuple_state():
    """Test DenseHistory with tuple state."""
    print("Test DenseHistory with tuple state...")
    
    # Create sample tuple state
    y0 = (jnp.array([1.0]), jnp.array([2.0, 3.0]))
    
    # Create history
    history = DenseHistory.create(capacity=10, y0=y0)
    
    # Verify dimensions
    assert history.state_dim == 3, f"Expected state_dim=3, got {history.state_dim}"
    assert history.treedef is not None, "treedef should not be None"
    
    # Create dense_info
    dense_info = {
        'y0': (jnp.array([1.0]), jnp.array([2.0, 3.0])),
        'y1': (jnp.array([2.0]), jnp.array([3.0, 4.0])),
        'k': (jnp.array([[0.1]] * 7), jnp.array([[0.2, 0.3]] * 7))
    }
    
    # Update
    history = history.update(t0=jnp.array(0.0), t1=jnp.array(1.0), dense_info=dense_info)
    
    # Evaluate
    y_out = history.evaluate(jnp.array(0.5))
    
    assert isinstance(y_out, tuple), f"Expected tuple, got {type(y_out)}"
    assert len(y_out) == 2, f"Expected 2 elements, got {len(y_out)}"
    assert y_out[0].shape == (1,), f"Expected shape (1,), got {y_out[0].shape}"
    assert y_out[1].shape == (2,), f"Expected shape (2,), got {y_out[1].shape}"
    
    print("✓ Tuple state test passed!")
    print("✓ Tuple state test passed!")

def test_dense_history_flat_array():
    """Test backward compatibility with flat array states."""
    print("Test DenseHistory with flat array (backward compatibility)...")
    
    # Create with state_dim (legacy API)
    history = DenseHistory.create(capacity=10, state_dim=3)
    
    assert history.state_dim == 3
    assert history.treedef is None, "treedef should be None for flat arrays"
    assert history.leaf_shapes is None, "leaf_shapes should be None for flat arrays"
    
    # Create dense_info with flat arrays
    dense_info = {
        'y0': jnp.array([1.0, 2.0, 3.0]),
        'y1': jnp.array([2.0, 3.0, 4.0]),
        'k': jnp.array([[0.1, 0.2, 0.3]] * 7)
    }
    
    # Update
    history = history.update(t0=jnp.array(0.0), t1=jnp.array(1.0), dense_info=dense_info)
    
    # Evaluate - should return flat array
    y_out = history.evaluate(jnp.array(0.5))
    
    assert isinstance(y_out, jnp.ndarray), f"Expected ndarray, got {type(y_out)}"
    # Note: y_out might be scalar (0-dim array) for single element, so check ndim
    assert y_out.shape == (3,), f"Expected shape (3,), got {y_out.shape}"
    print("✓ Flat array backward compatibility test passed!")
    print("✓ Flat array backward compatibility test passed!")

if __name__ == "__main__":
    print("=" * 60)
    print("PyTree Handling Atomic Tests")
    print("=" * 60)
    
    all_passed = True
    
    try:
        test_dense_history_flat_array()
    except Exception as e:
        print(f"✗ Flat array test FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        test_dense_history_dict_state()
    except Exception as e:
        print(f"✗ Dictionary state test FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        test_dense_history_tuple_state()
    except Exception as e:
        print(f"✗ Tuple state test FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED!")
    else:
        print("✗ SOME TESTS FAILED")
    print("=" * 60)
