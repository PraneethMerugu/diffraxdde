"""
RingHistory: Ring buffer with cubic Hermite interpolation.

This module implements a circular buffer for history storage with:
- O(1) insertion (amortized)
- O(log n) lookup via binary search
- Custom JVP/VJP for efficient autodiff

The custom autodiff implementation provides exact gradients for the
cubic Hermite interpolation, enabling gradient-based optimization
through delay terms.
"""

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
from jaxtyping import Array, Float, Int, Bool

from .._typing import typechecked
from ._base import AbstractHistory

__all__ = ["RingHistory"]

# Configuration constants
_MIN_H = 1e-9  # Minimum interval h to avoid division by zero
_INF_SENTINEL = -jnp.inf  # Sentinel value for empty buffer slots
_DEFAULT_SEARCH_METHOD = "scan"  # Default binary search method

class RingHistory(AbstractHistory):
    # --- Pillar 1: The State ---
    # We store (y, y') to enable Cubic Hermite Interpolation cheaply.
    # Shapes are (class RingHistory(AbstractHistory):
    data: Float[Array, "capacity dim"]
    write_idx: Int[Array, ""]
    total_steps: Int[Array, ""]
    capacity: int = eqx.field(static=True)
    state_shape: tuple = eqx.field(static=True)

    def __init__(self, capacity: int, state_shape: tuple, data: Float[Array, "capacity dim"] = None, 
                 write_idx: Int[Array, ""] = None, total_steps: Int[Array, ""] = None):
        self.capacity = capacity
        self.state_shape = state_shape
        
        # Calculate Flattened State Dimension
        # Row layout: [t, y0...yn, d0...dn]
        # Total columns: 1 + 2 * num_states
        num_states = int(np.prod(state_shape))
        dim = 1 + 2 * num_states
        
        self.data = data
        if self.data is None:
             self.data = jnp.zeros((capacity, dim))
             self.data = self.data.at[:, 0].set(-jnp.inf)
             
        self.write_idx = write_idx if write_idx is not None else jnp.array(0)
        self.total_steps = jnp.array(0) if total_steps is None else total_steps
    
    def __check_init__(self):
        """Validate initialization parameters."""
        if self.capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity}")
        if not self.state_shape:
            raise ValueError("state_shape must not be empty")

    @property
    @typechecked
    def times(self) -> Float[Array, "capacity"]:
        return self.data[:, 0]
        
    @property
    @typechecked
    def states(self) -> Float[Array, "capacity *state"]:
        # Shape: (Capacity, *StateShape)
        num_states = int(np.prod(self.state_shape))
        flat = self.data[:, 1 : 1 + num_states]
        if self.state_shape == ():
            return flat.squeeze(-1)
        return flat.reshape((self.capacity,) + self.state_shape)
        
    @property
    def derivatives(self):
        num_states = int(np.prod(self.state_shape))
        flat = self.data[:, 1 + num_states : 1 + 2 * num_states]
        if self.state_shape == ():
            return flat.squeeze(-1)
        return flat.reshape((self.capacity,) + self.state_shape)

    # --- Pillar 2: The Logic ---
    
    @eqx.filter_jit
    @typechecked
    def update(self, t: Float[Array, ""], y: Float[Array, "*state"], dy: Float[Array, "*state"]) -> "RingHistory":
        """
        Functional update: Returns a NEW RingHistory with one new entry.
        """
        # Flatten inputs
        y_flat = y.reshape(-1)
        dy_flat = dy.reshape(-1)
        
        # Concatenate into row: [t, y..., dy...]
        row = jnp.concatenate([t[None], y_flat, dy_flat])
        
        new_data = self.data.at[self.write_idx].set(row)
        new_write_idx = (self.write_idx + 1) % self.capacity
        new_total_steps = self.total_steps + 1
        return eqx.tree_at(
            lambda h: (h.data, h.write_idx, h.total_steps),
            self,
            (new_data, new_write_idx, new_total_steps)
        )

    @eqx.filter_jit
    @typechecked
    def evaluate(self, t: Float[Array, ""], search_method : str = "scan") -> Float[Array, "*state"]:
        """
        Retrieves y(t) using Cubic Hermite Interpolation.
        """
        # 1. Determine the logical order of the ring buffer
        # If full, the oldest element is at write_idx.
        # If not full, the oldest element is at 0.
        is_full = self.total_steps >= self.capacity
        start_idx = jnp.where(is_full, self.write_idx, 0)
        count = jnp.minimum(self.total_steps, self.capacity)

        # 2. Create a sorted view of times for searching
        # We roll 'times' so the logical start is at index 0.
        # We replace -inf with inf so empty slots appear at the end.
        times = self.data[:, 0]
        
        shifted_times = jnp.roll(times, -start_idx)
        search_times = jnp.where(shifted_times == -jnp.inf, jnp.inf, shifted_times)

        # 3. Find the interval [t_i, t_{i+1}]
        # Find i such that search_times[i] <= t <= search_times[i+1]
        idx = jnp.searchsorted(search_times, t, side="right", method=search_method) - 1
        
        # Clamp index to valid range [0, count - 2]
        # If count < 2, this clamps to 0, which handles the single-point edge case gracefully
        idx = jnp.clip(idx, 0, jnp.maximum(0, count - 2).astype(idx.dtype))

        # 4. Map logical indices back to physical ring buffer indices
        idx_0 = (idx + start_idx) % self.capacity
        # idx_1 = (idx + 1 + start_idx) % self.capacity # Can be computed inside

        # Cast idx_0 to float to pass as differentiable argument (avoid TracerError with nondiff_argnums, and avoid Int Diff error)
        return evaluate_core(self.data, t, idx_0.astype(jnp.float32), self.capacity, self.state_shape)




# --- Implementation ---

def _evaluate_impl(data, t, idx_0_f, capacity, state_shape):
    idx_0 = idx_0_f.astype(jnp.int32)
    cap = capacity
    
    idx_1 = (idx_0 + 1) % cap
    
    # 1. Gather Rows (Single memory op per index ideally)
    row0 = data[idx_0]
    row1 = data[idx_1]
    
    # 2. Split Rows
    # Row: [t, y..., dy...]
    num_states = int(np.prod(state_shape))
    
    t0 = row0[0]
    y0_flat = row0[1:1+num_states]
    d0_flat = row0[1+num_states:]
    
    t1 = row1[0]
    y1_flat = row1[1:1+num_states]
    d1_flat = row1[1+num_states:]
    
    # Reshape if needed (scalar assumption for now in logic below, but support vector)
    # The logic below works with flat vectors too if state_shape is ()
    y0 = y0_flat if state_shape != () else y0_flat[0]
    y1 = y1_flat if state_shape != () else y1_flat[0]
    d0 = d0_flat if state_shape != () else d0_flat[0]
    d1 = d1_flat if state_shape != () else d1_flat[0]
    
    h = t1 - t0
    h = jnp.where(h < 1e-9, 1.0, h)
    
    tau = (t - t0) / h
    tau2 = tau * tau
    tau3 = tau2 * tau

    h00 = 2 * tau3 - 3 * tau2 + 1
    h10 = tau3 - 2 * tau2 + tau
    h01 = -2 * tau3 + 3 * tau2
    h11 = tau3 - tau2

    res = h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1
    
    if state_shape != ():
        return res.reshape(state_shape)
    return res

# _evaluate_abstract is not needed for pure python function (JAX infers it)

# --- VJP Rule ---

def _evaluate_fwd(data, t, idx_0_f, capacity, state_shape):
    idx_0 = idx_0_f.astype(jnp.int32)
    # Retrieve Primal inline-like or just call impl?
    # We need intermediate values (h, tau) for residuals.
    
    cap = capacity
    idx_1 = (idx_0 + 1) % cap
    
    # 1. Gather Rows
    row0 = data[idx_0]
    row1 = data[idx_1]
    
    # 2. Split Rows
    num_states = int(np.prod(state_shape))
    
    t0 = row0[0]
    y0_flat = row0[1:1+num_states]
    d0_flat = row0[1+num_states:]
    
    t1 = row1[0]
    y1_flat = row1[1:1+num_states]
    d1_flat = row1[1+num_states:]
    
    y0 = y0_flat if state_shape != () else y0_flat[0]
    y1 = y1_flat if state_shape != () else y1_flat[0]
    d0 = d0_flat if state_shape != () else d0_flat[0]
    d1 = d1_flat if state_shape != () else d1_flat[0]
    
    h = t1 - t0
    h = jnp.where(h < 1e-9, 1.0, h)
    inv_h = 1.0 / h
    
    tau = (t - t0) * inv_h
    tau2 = tau * tau
    tau3 = tau2 * tau

    H00 = 2 * tau3 - 3 * tau2 + 1
    H10 = tau3 - 2 * tau2 + tau
    H01 = -2 * tau3 + 3 * tau2
    H11 = tau3 - tau2

    y = H00 * y0 + H10 * h * d0 + H01 * y1 + H11 * h * d1
    
    # Save optimized residuals
    residuals = (t, t0, t1, y0, y1, d0, d1, idx_0, idx_1, capacity, data.shape, state_shape, h, inv_h, tau)
    
    if state_shape != ():
        y = y.reshape(state_shape)
        
    return y, residuals

def _evaluate_bwd(residuals, g):
    t, t0, t1, y0, y1, d0, d1, idx_0, idx_1, capacity, data_shape, state_shape, h, inv_h, tau = residuals
    
    tau2 = tau * tau
    tau3 = tau2 * tau
    
    H00 = 2 * tau3 - 3 * tau2 + 1
    H10 = tau3 - 2 * tau2 + tau
    H01 = -2 * tau3 + 3 * tau2
    H11 = tau3 - tau2
    
    H00_p = 6*tau2 - 6*tau
    H10_p = 3*tau2 - 4*tau + 1
    H01_p = -6*tau2 + 6*tau
    H11_p = 3*tau2 - 2*tau
    
    # Vector-Jacobian Products
    sum_g_y0 = jnp.sum(g * y0)
    sum_g_y1 = jnp.sum(g * y1)
    sum_g_d0 = jnp.sum(g * d0)
    sum_g_d1 = jnp.sum(g * d1)
    
    dL_dtau = (sum_g_y0 * H00_p + 
               sum_g_d0 * h * H10_p + 
               sum_g_y1 * H01_p + 
               sum_g_d1 * h * H11_p)
               
    dL_dh_exp = (sum_g_d0 * H10 + sum_g_d1 * H11)
    
    # Output Gradients
    
    # w.r.t t
    grad_t = dL_dtau * inv_h
    
    # w.r.t t0
    grad_t0 = dL_dtau * ((tau - 1) * inv_h) - dL_dh_exp
    
    # w.r.t t1
    grad_t1 = dL_dtau * (-tau * inv_h) + dL_dh_exp
    
    # w.r.t y0, y1, d0, d1
    grad_y0 = g * H00
    grad_y1 = g * H01
    grad_d0 = g * (h * H10)
    grad_d1 = g * (h * H11)
    
    # Reconstruct gradients for data array
    # The data array is (capacity, dim), where dim = 1 + 2*num_states
    # We need to create a zero array of data_shape and scatter the gradients into it.
    
    # Initialize zero gradients for data
    grad_data = jnp.zeros(data_shape)
    
    # Flatten g for scattering
    g_flat = g.reshape(-1) if state_shape != () else g
    
    # Calculate gradients for the elements within row0 and row1
    # grad_t0, grad_y0, grad_d0
    # grad_t1, grad_y1, grad_d1
    
    # For t0
    grad_data = grad_data.at[idx_0, 0].add(grad_t0)
    # For y0
    grad_data = grad_data.at[idx_0, 1 : 1 + g_flat.shape[-1]].add(grad_y0.reshape(-1))
    # For d0
    grad_data = grad_data.at[idx_0, 1 + g_flat.shape[-1] :].add(grad_d0.reshape(-1))
    
    # For t1
    grad_data = grad_data.at[idx_1, 0].add(grad_t1)
    # For y1
    grad_data = grad_data.at[idx_1, 1 : 1 + g_flat.shape[-1]].add(grad_y1.reshape(-1))
    # For d1
    grad_data = grad_data.at[idx_1, 1 + g_flat.shape[-1] :].add(grad_d1.reshape(-1))
    
    # Return gradients for (data, t, idx_0_f)
    # idx_0_f is an integer index, so its gradient is None
    return grad_data, grad_t, None

# --- JVP Rule ---

def _evaluate_jvp(capacity, state_shape, primals, tangents):
    # OBSERVED BEHAVIOR: JAX passes nondiff args FIRST, then primals, then tangents.
    
    data, t, idx_0_f = primals
    d_data, d_t, _ = tangents # Ignore d_idx_0

    idx_0 = idx_0_f.astype(jnp.int32)
    cap = capacity
    
    idx_1 = (idx_0 + 1) % cap
    
    # 1. Gather Rows Primal
    row0 = data[idx_0]
    row1 = data[idx_1]
    
    # 2. Gather Rows Tangent
    d_row0 = d_data[idx_0]
    d_row1 = d_data[idx_1]
    
    # Split
    num_states = int(np.prod(state_shape))
    
    # Primal Extraction
    t0 = row0[0]
    y0_flat = row0[1:1+num_states]
    d0_flat = row0[1+num_states:]
    
    t1 = row1[0]
    y1_flat = row1[1:1+num_states]
    d1_flat = row1[1+num_states:]
    
    y0 = y0_flat if state_shape != () else y0_flat[0]
    y1 = y1_flat if state_shape != () else y1_flat[0]
    d0 = d0_flat if state_shape != () else d0_flat[0]
    d1 = d1_flat if state_shape != () else d1_flat[0]
    
    # Tangent Extraction
    dt0 = d_row0[0]
    dy0_flat = d_row0[1:1+num_states]
    dd0_flat = d_row0[1+num_states:]
    
    dt1 = d_row1[0]
    dy1_flat = d_row1[1:1+num_states]
    dd1_flat = d_row1[1+num_states:]

    dy0 = dy0_flat if state_shape != () else dy0_flat[0]
    dy1 = dy1_flat if state_shape != () else dy1_flat[0]
    dd0 = dd0_flat if state_shape != () else dd0_flat[0]
    dd1 = dd1_flat if state_shape != () else dd1_flat[0]

    # Shared computation
    h = t1 - t0
    h = jnp.where(h < 1e-9, 1.0, h)
    inv_h = 1.0 / h
    
    tau = (t - t0) * inv_h
    
    # Basis functions
    tau2 = tau * tau
    tau3 = tau2 * tau
    H00 = 2 * tau3 - 3 * tau2 + 1
    H10 = tau3 - 2 * tau2 + tau
    H01 = -2 * tau3 + 3 * tau2
    H11 = tau3 - tau2
    
    # Primal Output
    y_primal = H00 * y0 + H10 * h * d0 + H01 * y1 + H11 * h * d1
    
    # Derivatives of Basis w.r.t tau
    # Factored forms for slight potential optimization
    # H00_p = 6*tau*(tau-1)
    H00_p = 6*tau2 - 6*tau
    H10_p = 3*tau2 - 4*tau + 1
    H01_p = -6*tau2 + 6*tau
    H11_p = 3*tau2 - 2*tau
    
    # Partial w.r.t t
    # dP/dt = dP/dtau * (1/h)
    dP_dtau = H00_p*y0 + H10_p*h*d0 + H01_p*y1 + H11_p*h*d1
    dP_dt = dP_dtau * inv_h
    
    # Partial w.r.t h
    # dP/dh = H10*d0 + H11*d1
    dP_dh_explicit = H10*d0 + H11*d1
    
    # Partial w.r.t t0
    # dP/dt0 = dP/dtau * (tau - 1)/h - dP/dh
    dP_dt0 = dP_dtau * ((tau - 1) * inv_h) - dP_dh_explicit
    
    # Partial w.r.t t1
    # dP/dt1 = dP/dtau * (-tau * inv_h) + dP/dh
    dP_dt1 = dP_dtau * (-tau * inv_h) + dP_dh_explicit
    
    # Total Tangent Sum
    dot_P = (dP_dt * d_t + 
             dP_dt0 * dt0 + dP_dt1 * dt1 + 
             H00 * dy0 + H01 * dy1 + 
             (H10 * h) * dd0 + (H11 * h) * dd1)
             
    if state_shape != ():
        y_primal = y_primal.reshape(state_shape)
        dot_P = dot_P.reshape(state_shape)
        
    return y_primal, dot_P



# --- VJP Rule ---


# 1. Inner: Custom VJP
_evaluate_core_vjp = jax.custom_vjp(_evaluate_impl, nondiff_argnums=(3, 4))
_evaluate_core_vjp.defvjp(_evaluate_fwd, _evaluate_bwd)

# 2. Outer: Custom JVP (wrapping the VJP-enabled function)
evaluate_core = jax.custom_jvp(_evaluate_core_vjp, nondiff_argnums=(3, 4))
evaluate_core.defjvp(_evaluate_jvp, symbolic_zeros=True)
