# DiffraxDDE Documentation

DiffraxDDE is a JAX-based library for solving Delay Differential Equations (DDEs). It is built as a middleware layer on top of **Diffrax**, enabling the use of efficient, high-order, adaptive-step solvers for DDEs with full JAX autodiff application (JIT, grad, vmap).

## Table of Contents
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
- [API Reference](#api-reference)
    - [ddeint](#ddeint)
    - [RetardedWrapper](#retardedwrapper)
    - [DenseHistory](#densehistory)
    - [FunctionHistory](#functionhistory)
    - [CompositeHistory](#compositehistory)
- [Advanced Usage](#advanced-usage)
    - [Discontinuities](#discontinuities)
    - [State-Dependent Delays](#state-dependent-delays)

---

## Installation

Currently, DiffraxDDE is available via source. You can install it by cloning the repository:

```bash
git clone https://github.com/your-repo/DelayDiffrax.git
cd DelayDiffrax
pip install -e .
```

**Requirements:**
- `jax`
- `equinox`
- `diffrax`
- `jaxtyping`

---

## Quick Start

Here is a simple example solving the Mackey-Glass equation, a classic DDE:

$$ y'(t) = \frac{\beta y(t-\tau)}{1 + y(t-\tau)^n} - \gamma y(t) $$

```python
import jax.numpy as jnp
import diffrax
from solver import ddeint

def mackey_glass():
    # Parameters
    beta, gamma, tau, n = 0.2, 0.1, 17.0, 10.0
    
    # Vector field
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return beta * y_tau / (1 + y_tau**n) - gamma * y
    
    # 1. Define DDE Term
    term = diffrax.ODETerm(vector_field)
    
    # 2. Solve using ddeint
    sol = ddeint(
        terms=term,
        solver=diffrax.Tsit5(),  # Use any Diffrax solver
        t0=0.0,
        t1=500.0,
        y0=jnp.array([0.5]),
        initial_history=lambda t: jnp.array([0.5]),  # History for t < t0
        dt0=0.1,
        history_capacity=3000,   # Memory buffer size
        constant_delays=(tau,)   # Optional: Helps stepper handle discontinuities
    )
    
    return sol

ts, ys = mackey_glass()
```

---

## Core Concepts

### Middleware Architecture
DiffraxDDE does not reimplement ODE solvers. Instead, it wraps existing Diffrax solvers (like `Tsit5`, `Dopri5`, `Kvaerno5`) with a `RetardedWrapper`. This wrapper:
1.  Intercepts each step.
2.  Stores the step's "dense output" (interpolation data) into a `DenseHistory` buffer.
3.  Injects the `history` object into the vector field so you can compute $y(t - \tau)$.

### History Management
DDEs require knowledge of the state at past times.
-   **FunctionHistory**: Represents history for $t < t_0$ (usually a fixed initial function).
-   **DenseHistory**: Represents history for $t \ge t_0$. It stores data in a pre-allocated JAX array (Ring Buffer) and uses the solver's native interpolation (e.g., 4th order polynomial for Tsit5) to query past values.
-   **CompositeHistory**: Automatically switches between `FunctionHistory` and `DenseHistory` depending on the query time.

---

## API Reference

### `ddeint`

```python
def ddeint(
    terms: diffrax.AbstractTerm,
    solver: diffrax.AbstractSolver,
    t0: float,
    t1: float,
    y0: PyTree[Array],
    initial_history: Callable[[float], PyTree[Array]],
    initial_history_derivative: Callable[[float], PyTree[Array]] = None,
    args: Any = None,
    dt0: float = None,
    history_capacity: int = 1000,
    constant_delays: tuple[float, ...] = None,
    jumps: list[float] = None,
    state_dependent_delay: Callable[[float, PyTree[Array]], float] = None,
    **kwargs
) -> diffrax.Solution
```

A convenience wrapper around `diffrax.diffeqsolve` for DDEs.

**Arguments:**
-   **terms**: The vector field, typically `diffrax.ODETerm(func)`. `func` must accept `(t, y, args)` where `args['history']` is the history object.
-   **solver**: The Diffrax solver to use (e.g., `diffrax.Tsit5()`).
-   **t0**, **t1**: Integration interval.
-   **y0**: Initial state at $t_0$.
-   **initial_history**: Function $h(t)$ returning the state for $t < t_0$.
-   **initial_history_derivative**: (Optional) Function returning derivative of history. Used if solver requires derivatives at start.
-   **history_capacity**: Size of the ring buffer. Must be large enough to hold history for the max delay duration. If unsure, overestimate.
-   **constant_delays**: (Optional) Tuple of delay values. If provided, enables `JumpStepController` to automatically track discontinuities caused by these delays.
-   **kwargs**: Additional arguments passed to `diffrax.diffeqsolve` (e.g., `saveat`, `max_steps`).

---

### `RetardedWrapper`

```python
class RetardedWrapper(diffrax.AbstractWrappedSolver)
```

Wraps a Diffrax solver to manage DDE history. You typically don't need to instantiate this directly if you use `ddeint`.

**Usage:**
```python
inner_solver = diffrax.Tsit5()
solver = RetardedWrapper(inner_solver, history_capacity=1000)
```

---

### `DenseHistory`

```python
class DenseHistory(eqx.Module)
```

A ring buffer that stores dense output from the solver.

-   **.evaluate(t)**: Returns the state interpolation at time `t`.
-   **.evaluate_derivative(t)**: Returns the derivative interpolation at time `t`.

**Key Features:**
-   **Solver-Agnostic**: Identifies the interpolation scheme of the wrapped solver (e.g., uses 3rd order Hermite for Heun, 4th order for Tsit5).
-   **Autodiff**: Fully differentiable.

---

### `CompositeHistory`

```python
class CompositeHistory(eqx.Module)
```

Combines `initial_history` and `computed_history`.

-   If `t < t0`, calls `initial_history(t)`.
-   If `t >= t0`, calls `computed_history.evaluate(t)`.

This is the object passed to your vector field as `args['history']`.

---

### `InterpolationHistory`

```python
class InterpolationHistory(eqx.Module)
```

Wraps a Diffrax `DenseInterpolation` object to act as history.

**Usage:** used when chaining solutions manually.
1. Solve for $t \in [t_0, t_1]$.
2. Wrap `sol.interpolation` in `InterpolationHistory`.
3. Use this as `initial_history` for the next solve $t \in [t_1, t_2]$.

### `StackedInterpolationHistory` (Paged History)

```python
class StackedInterpolationHistory(eqx.Module)
```

Wraps a stack of interpolation objects (e.g. results from `jax.lax.scan` or `jax.vmap`).

**Attributes:**
- **stacked_interpolation**: The interpolation object where leaves have shape `(num_chunks, ...)`
- **chunk_size**: Duration of each time chunk.
- **t_start**: Global start time.

**Mechanism:**
When `evaluate(t)` is called:
1. Calculates which chunk index covers time `t` (`idx = (t - t_start) // chunk_size`).
2. Slices the stacked interpolation to get the specific chunk.
3. Evaluates that chunk.

This enables **"Paged Memory"** for extremely long history or variable delays where a single ring buffer is insufficient. You can solve the DDE in small windows using `jax.lax.scan`, stacking the outputs, and this class automatically routes queries to the correct "page" (chunk).

---

## Advanced Usage

### Discontinuities

DDEs often have discontinuities in derivatives at $t_0, t_0+\tau, t_0+2\tau, etc$. Standard ODE solvers may lose accuracy if they step over these points blindly.

DiffraxDDE provides **Step Controllers** to handle this:

1.  **Constant Delays**: Pass `constant_delays=(tau,)` to `ddeint`. It will use a `JumpStepController` that forces the solver to step EXACTLY at discontinuity points $t_0 + k\tau$.
2.  **Known Jumps**: Pass `jumps=[t1, t2, ...]` to explicitly specify discontinuity times.

### State-Dependent Delays

For delays of the form $\tau = \tau(t, y)$, the discontinuity locations depend on the solution itself.

Pass `state_dependent_delay` function to `ddeint`:

```python
def delay_fn(t, y):
    return 1.0 + 0.5 * y[0]  # tau depends on state

sol = ddeint(..., state_dependent_delay=delay_fn)
```

This uses a root-finding approach (via `optimistix` if available, or internal logic) to predict the next discontinuity and stop the solver exactly there.
