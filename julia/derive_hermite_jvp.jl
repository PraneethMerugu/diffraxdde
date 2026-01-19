using Pkg
Pkg.activate(temp=true)
Pkg.add("Symbolics")
Pkg.add("Latexify")
using Symbolics
using Latexify
# Define variables
@variables t t0 t1 y0 y1 d0 d1
@variables h tau
# Definitions
h_expr = t1 - t0
tau_expr = (t - t0) / h
# Basis functions
H00 = 2 * tau^3 - 3 * tau^2 + 1
H10 = tau^3 - 2 * tau^2 + tau
H01 = -2 * tau^3 + 3 * tau^2
H11 = tau^3 - tau^2
# Cubic Hermite Interpolant P(t)
P = H00 * y0 + H10 * h * d0 + H01 * y1 + H11 * h * d1
println("--- Symbolic Derivations for RingHistory ---")
println("P = ", P)
# 1. Gradients w.r.t State and Derivatives (y0, y1, d0, d1)
println("\n--- 1. Gradients w.r.t State and Derivatives ---")
grad_y0 = Symbolics.derivative(P, y0)
grad_y1 = Symbolics.derivative(P, y1)
grad_d0 = Symbolics.derivative(P, d0)
grad_d1 = Symbolics.derivative(P, d1)
println("d P / d y0 = ", grad_y0)
println("d P / d y1 = ", grad_y1)
println("d P / d d0 = ", grad_d0)
println("d P / d d1 = ", grad_d1)
# 2. Gradients w.r.t Time (t, t0, t1) via full substitution
P_full = substitute(P, Dict(tau => tau_expr, h => h_expr))
println("\n--- 2. Gradients w.r.t Time (t, t0, t1) ---")
grad_t = Symbolics.derivative(P_full, t)
grad_t0 = Symbolics.derivative(P_full, t0)
grad_t1 = Symbolics.derivative(P_full, t1)
println("d P / d t  = ", simplify(grad_t; expand=true))
println("d P / d t0 = ", simplify(grad_t0; expand=true))
println("d P / d t1 = ", simplify(grad_t1; expand=true))
# Validation of our manual chain rule components
println("\n--- 3. Validation of Chain Rule Components ---")
# Manually define derivatives of basis functions w.r.t tau
H00_p = Symbolics.derivative(H00, tau)
H10_p = Symbolics.derivative(H10, tau)
H01_p = Symbolics.derivative(H01, tau)
H11_p = Symbolics.derivative(H11, tau)
dP_dtau = H00_p * y0 + H10_p * h * d0 + H01_p * y1 + H11_p * h * d1
dP_dh_explicit = H10 * d0 + H11 * d1 # Only terms with explicit h factor
# Verify dP/dt = (dP/dtau) * (1/h)
lhs = simplify(grad_t; expand=true)
rhs = simplify(substitute(dP_dtau * (1 / h_expr), Dict(tau => tau_expr, h => h_expr)); expand=true)
diff = simplify(lhs - rhs; expand=true)
println("dP/dt Match: ", iszero(diff))
if !iszero(diff)
    println("  Diff: ", diff)
end
# Verify dP/dt0 = (dP/dtau) * (tau - 1)/h + dP/dh_explicit * (-1)
# Note: partial derivative of h w.r.t t0 is -1
term1 = dP_dtau * ((tau - 1) / h)
term2 = dP_dh_explicit * (-1)
rhs_t0 = simplify(substitute(term1 + term2, Dict(tau => tau_expr, h => h_expr)); expand=true)
diff_t0 = simplify(grad_t0 - rhs_t0; expand=true)
println("dP/dt0 Match: ", iszero(diff_t0))
if !iszero(diff_t0)
    println("  Diff: ", diff_t0)
end
# Verify dP/dt1 = (dP/dtau) * (-tau/h) + dP/dh_explicit * (1)
# Note: partial derivative of h w.r.t t1 is 1
term1 = dP_dtau * (-tau / h)
term2 = dP_dh_explicit * (1)
rhs_t1 = simplify(substitute(term1 + term2, Dict(tau => tau_expr, h => h_expr)); expand=true)
diff_t1 = simplify(grad_t1 - rhs_t1; expand=true)
println("dP/dt1 Match: ", iszero(diff_t1))
if !iszero(diff_t1)
    println("  Diff: ", diff_t1)
end
println("\n--- LaTeX Output ---")
println("d P / d \\tau = ")
println(latexify(dP_dtau))
println("d P / d h_{explicit} = ")
println(latexify(dP_dh_explicit))