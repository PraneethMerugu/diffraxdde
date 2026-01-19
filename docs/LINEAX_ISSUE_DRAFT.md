# GitHub Issue Draft for lineax

**Copy this content when filing the issue at:** https://github.com/patrick-kidger/lineax/issues/new

---

## Title
`TracerBoolConversionError` in LU solver when used with implicit ODE/DDE solvers

## Description

### Problem Summary
The `LU` linear solver in lineax 0.0.8 causes a `TracerBoolConversionError` when used with implicit Runge-Kutta solvers from diffrax (e.g., Kvaerno5). This prevents users from solving stiff differential equations with implicit methods.

### Error Location
**File**: `lineax/_solver/lu.py`  
**Line**: 61  
**Code**:
```python
trans = 1 if transpose else 0
```

### Error Message
```
jax.errors.TracerBoolConversionError: Attempted boolean conversion of traced array with shape bool[].
The error occurred while tracing the function _fn at /path/to/equinox/_eval_shape.py:31 for jit.
This concrete value was not available in Python because it depends on the value of the argument _dynamic[1][1][1][2].
```

### Root Cause
The `transpose` variable is part of the solver state tuple `_LUState` and becomes a JAX tracer during JIT compilation. Using Python's `if/else` statement on a tracer causes the error because JAX cannot determine which branch to take at compile time.

### Minimal Reproduction

```python
import jax
import jax.numpy as jnp
import diffrax

jax.config.update("jax_enable_x64", True)

# Simple stiff ODE
def vector_field(t, y, args):
    # Stiff system: y' = -100*y + sin(t)
    return -100.0 * y + jnp.sin(t)

term = diffrax.ODETerm(vector_field)
solver = diffrax.Kvaerno5()  # Implicit RK method

try:
    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=0.0,
        t1=10.0,
        dt0=0.01,
        y0=jnp.array([0.0]),
        stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7),
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 10, 100)),
        max_steps=10000,
    )
    print("Success!")
except jax.errors.TracerBoolConversionError as e:
    print(f"Error: {e}")
```

### Expected Behavior
The LU solver should work with traced boolean values, similar to how other JAX-compatible code handles control flow.

### Proposed Fix
Replace the Python `if/else` with a JAX-compatible alternative. Here are two options:

**Option 1**: Use `jax.lax.cond` (preferred for correctness)
```python
import jax.lax as lax

trans = lax.cond(
    transpose,
    lambda _: 1,
    lambda _: 0,
    operand=None
)
```

**Option 2**: Make `transpose` a static argument
If `transpose` is always known at compile time, mark it as static in the relevant `jax.jit` calls.

**Option 3**: Use array operations
```python
trans = jnp.where(transpose, 1, 0)
```
Note: This may still cause issues if `lu_solve` requires a concrete integer. In that case, Option 1 is preferred.

### Workaround
Users can currently bypass this bug by using alternative linear solvers:

```python
import optimistix as optx
import lineax as lx

# Use QR or SVD instead of LU
solver = diffrax.Kvaerno5(
    root_finder=optx.Newton(
        rtol=1e-5,
        atol=1e-7,
        linear_solver=lx.QR()  # or lx.SVD()
    )
)
```

### Environment
- **lineax version**: 0.0.8
- **jax version**: 0.8.2
- **diffrax version**: 0.7.0
- **Python version**: 3.13
- **Platform**: macOS (also affects Linux)

### Impact
This bug prevents users from:
- Solving stiff ODEs/DDEs with implicit Runge-Kutta methods
- Using lineax's default LU solver with any traced control flow
- Leveraging the performance benefits of implicit integration for stiff problems

### Additional Context
This issue was discovered while implementing delay differential equation (DDE) solvers using diffrax. The bug affects any use case where the LU solver's `transpose` parameter might be determined during JIT compilation rather than at definition time.

### Related Issues
- JAX documentation on TracerBoolConversionError: https://jax.readthedocs.io/en/latest/errors.html#jax.errors.TracerBoolConversionError

---

**Would you like me to submit a PR with a fix?** I'm happy to contribute if you can point me to your preferred solution approach.

Thank you for maintaining this excellent library!
