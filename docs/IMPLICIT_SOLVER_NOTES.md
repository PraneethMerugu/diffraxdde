# Implicit Solver Support - Known Limitations

## Status: ⚠️ Partially Supported

DiffraxDDE supports implicit solvers (e.g., `Kvaerno3`, `Kvaerno5`) for stiff DDEs, but there is a **known bug in the lineax library** (version 0.0.8) that can cause crashes in certain scenarios.

## The Bug

**Location**: `lineax/_solver/lu.py`, line 61  
**Error**: `TracerBoolConversionError: Attempted boolean conversion of traced array`

**Root Cause**: The LU solver in lineax uses Python's `if/else` statement on a JAX tracer:
```python
trans = 1 if transpose else 0  # Fails with traced values
```

This causes crashes when:
- Using implicit Runge-Kutta solvers (Kvaerno methods)
- The solver performs Newton iterations requiring LU decomposition
- The transpose flag becomes part of the traced computation

## What Works ✅

1. **Simple stiff DDEs** with implicit solvers (see Example 1 in `examples/09_stiff_dde.py`)
2. **All explicit solvers** (Tsit5, Dopri5, etc.) work perfectly
3. **Mildly stiff problems** can often be solved with explicit methods using tight tolerances

## What Fails ❌

1. **Very stiff DDEs** with complex dynamics (e.g., Van der Pol with delay)
2. **Long integration times** with implicit solvers
3. Scenarios where the LU solver's transpose path is triggered during Newton iterations

## Workarounds

### ✅ Option 1: Use QR or SVD Linear Solvers (RECOMMENDED)

**This is the best workaround** - it completely avoids the lineax LU bug while maintaining implicit solver performance.

```python
import optimistix as optx
import lineax as lx
import diffrax

# Option 1a: QR decomposition (faster)
solver = diffrax.Kvaerno5(
    root_finder=optx.Newton(
        rtol=1e-5,
        atol=1e-7,
        linear_solver=lx.QR()
    )
)

# Option 1b: SVD (more robust for ill-conditioned systems)
solver = diffrax.Kvaerno5(
    root_finder=optx.Newton(
        rtol=1e-5,
        atol=1e-7,
        linear_solver=lx.SVD()
    )
)

# Use with ddeint
sol = ddeint(
    term,
    solver,
    t0=0.0,
    t1=100.0,
    y0=y0,
    initial_history=lambda t: y0,
    stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7),
)
```

**Pros**: 
- ✅ Completely bypasses the LU bug
- ✅ Maintains implicit solver efficiency
- ✅ Works for all stiffness levels
- ✅ Tested and verified

**Cons**: 
- Slightly slower than LU decomposition
- May require `optimistix` and `lineax` imports

**Performance**: QR is faster but less robust; SVD is slower but handles ill-conditioned Jacobians better.

### Option 2: Use Explicit Solvers with Tight Tolerances

For less stiff problems, explicit solvers work well:

```python
sol = ddeint(
    term,
    diffrax.Tsit5(),  # Explicit solver
    t0=0.0,
    t1=100.0,
    y0=y0,
    initial_history=lambda t: y0,
    stepsize_controller=diffrax.PIDController(
        rtol=1e-7,  # Tighter tolerances
        atol=1e-9,
    ),
    max_steps=100000,  # Allow more steps
)
```

**Pros**: Reliable, no bugs  
**Cons**: May require many steps for stiff problems

### Option 3: Enable 64-bit Precision

Always recommended for numerical stability:
```python
import jax
jax.config.update("jax_enable_x64", True)
```

This can improve stability and may allow implicit solvers to work in more cases.

## Tested Workarounds Summary

| Configuration | Status | Performance | Recommendation |
|--------------|--------|-------------|----------------|
| Kvaerno5 + QR | ✅ Works | Fast | **Best choice for most cases** |
| Kvaerno5 + SVD | ✅ Works | Moderate | Use for ill-conditioned systems |
| Kvaerno5 (default LU) | ❌ Fails | N/A | Avoid until lineax fixes bug |
| Tsit5 (explicit) | ✅ Works | Varies | Use for mildly stiff problems |

## Implementation Details

### RetardedWrapper Property Delegation

The `RetardedWrapper` correctly delegates all necessary properties for implicit solvers:

```python
def __getattr__(self, name: str) -> Any:
    return getattr(self.solver, name)
```

This generic delegation ensures that **any** attribute required by the solver (including `scan_kind`, `tableau`, `root_finder`, etc.) is automatically passed through. This makes `RetardedWrapper` robust to future changes in Diffrax solver internals.

These delegations are **correct and complete**. The bug is entirely in the lineax library.

## Upstream Status

- **lineax version**: 0.0.8 (latest on PyPI)
- **Bug status**: Not yet fixed in main branch (as of Jan 2026)
- **Issue filed**: [Pending]

## Recommendations

1. **For stiff DDEs**: Use Kvaerno5 with QR or SVD linear solver (see Option 1 above) ⭐ **RECOMMENDED**
2. **For mildly stiff problems**: Use explicit solvers (Tsit5, Dopri5) with tight tolerances
3. **Always use 64-bit precision**: `jax.config.update("jax_enable_x64", True)`
4. **Monitor lineax updates**: Check for newer versions that fix the LU bug
5. **Report issues**: File bugs if you encounter numerical instability

## Testing

Run the test suite to verify your configuration:
```bash
python examples/09_stiff_dde.py
```

Expected results:
- ✅ Example 1 (Stiff Relaxation Oscillator): Should complete successfully
- ❌ Example 2 (Van der Pol): May fail with lineax bug

## References

- Lineax repository: https://github.com/patrick-kidger/lineax
- JAX tracing documentation: https://jax.readthedocs.io/en/latest/errors.html#jax.errors.TracerBoolConversionError
- Diffrax implicit solvers: https://docs.kidger.site/diffrax/api/solvers/ode_solvers/#implicit-runge-kutta-methods
