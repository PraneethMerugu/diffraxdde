
# Analysis: Suitability for Stochastic Delay Differential Equations (SDDEs)

## Executive Summary
The `DiffraxDDE` codebase **is capable** of solving Stochastic Delay Differential Equations (SDDEs) out-of-the-box, thanks to its modular, solver-agnostic design. However, there are theoretical limitations regarding the strong order of convergence due to how history interpolation handles the stochastic component.

## 1. Current Compatibility
The system works because:
1.  **Middleware Architecture**: `RetardedWrapper` wraps *any* `diffrax` solver. It delegates term structure and stepping logic to the inner solver.
2.  **MultiTerm Support**: SDEs in `diffrax` use `MultiTerm` (Drift + Diffusion). `RetardedWrapper` does not inspect the terms, passing them blindly to the inner solver, which correctly handles the split.
3.  **Adaptive History**: `DenseHistory` adapts to the `interpolation_cls` of the inner solver. For SDE solvers like `EulerHeun`, this is typically `LocalLinearInterpolation`.

### verification
A test script successfully solved the SDDE:
$$ dY(t) = -Y(t-1)dt + 0.1 Y(t) dW_t $$
using `diffrax.EulerHeun`.

## 2. Limitations & Caveats

### History Interpolation (The "Brownian Bridge" Problem)
*   **Issue**: `DenseHistory` stores the state at step boundaries ($t_i, y_i$). When querying history at $t \in (t_i, t_{i+1})$, it uses the solver's interpolation (usually Linear or Cubic Hermite).
*   **Impact**: This creates a "smoothed" history path. The detailed Brownian motion fluctuation *between* steps is lost.
*   **Result**: 
    - For **Drift-delayed** terms ($f(Y(t-\tau))$): The error is generally acceptable for low-order solvers (Euler/Heun).
    - For **Diffusion-delayed** terms ($g(Y(t-\tau))dW_t$): The lack of correct stochastic interpolation (Brownian Bridge) means the history term is effectively a "mean" approximation. This prevents high-order strong convergence.

### Step Controllers
*   `JumpStepController` works correctly to enforce steps at discontinuity points ($t_0 + k\tau$). This is beneficial even for SDDEs to handle the initial history discontinuity propagation.

## 3. Recommendations for Use
To solve SDDEs with this codebase:
1.  **Use `diffrax` SDE Solvers**: Pass `solver=diffrax.EulerHeun()` or `diffrax.EulerMaruyama()` to `ddeint`.
2.  **Construct Terms Manually**: create a `diffrax.MultiTerm` with `ODETerm` (Drift) and `ControlTerm` (Diffusion).
3.  **Small Steps**: Since history interpolation is simplified, use smaller `dt` or stricter tolerances to minimize the error from the "smoothed" history approximation.
4.  **Avoid High-Order SDE Solvers**: Do not use high-order SDE methods expecting $>1.0$ strong order, as the history interpolation bottleneck will likely degrade it to order $0.5$ or $1.0$ anyway.

## Example Code
```python
import jax.numpy as jnp
import diffrax
from solver import ddeint

def drift(t, y, args):
    history = args['history']
    return -history.evaluate(t - 1.0)

def diffusion(t, y, args):
    return 0.1 * y

term = diffrax.MultiTerm(
    diffrax.ODETerm(drift),
    diffrax.ControlTerm(diffusion, diffrax.VirtualBrownianTree(t0=0., t1=10., tol=1e-3, shape=(), key=jax.random.PRNGKey(0)))
)

## 4. Variable Delays & Discontinuities
We investigated using `optimistix` to track state-dependent discontinuities ($t - \tau(t, y) = T_{jump}$) to improve order.
- **Finding**: This approach is **unstable** for SDDEs.
- **Reason**: The delay function becomes stochastic. Finding the "hitting time" of a rough Brownian path against a boundary is mathematically ill-posed for standard numerical root-finders. This leads to excessive stepping (Zeno behavior) as the solver attempts to locate a fractal boundary.
- **Recommendation**: Do not use `StateDependentJumpTracker` for stochastic problems. Reliance on `StochasticHistory` (Brownian Bridge) with fixed steps is the robust approach, providing Order 0.5 - 1.0 convergence without stability risks.
