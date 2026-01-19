"""
Gradio Frontend: Mackey-Glass Equation Explorer

Interactive visualization of the Mackey-Glass chaotic DDE:
    y'(t) = β * y(t-τ) / (1 + y(t-τ)^n) - γ * y(t)
"""

import gradio as gr
import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io
import sys
import os

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint


def solve_mackey_glass(beta, gamma, tau, n, t_end, y0):
    """Solve the Mackey-Glass equation with given parameters."""
    
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return beta * y_tau / (1 + y_tau**n) - gamma * y
    
    y0_arr = jnp.array([y0])
    initial_history = lambda t: jnp.array([y0])
    
    term = diffrax.ODETerm(vector_field)
    n_points = int(t_end * 10) + 1
    ts = jnp.linspace(0, t_end, n_points)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=float(t_end), y0=y0_arr,
        initial_history=initial_history,
        dt0=0.1,
        history_capacity=int(t_end / 0.1) + 100,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=int(t_end * 100),
    )
    
    return sol.ts, sol.ys.flatten()


def create_plots(beta, gamma, tau, n, t_end, y0):
    """Generate time series and phase portrait plots."""
    try:
        ts, ys = solve_mackey_glass(beta, gamma, tau, n, t_end, y0)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Time series (skip transient)
        transient_idx = min(len(ts) // 4, int(100 / (t_end / len(ts))))
        axes[0].plot(ts[transient_idx:], ys[transient_idx:], 'b-', linewidth=0.5)
        axes[0].set_xlabel('Time', fontsize=12)
        axes[0].set_ylabel('y(t)', fontsize=12)
        axes[0].set_title('Time Series (after transient)', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        
        # Phase portrait
        tau_steps = max(1, int(tau / (t_end / len(ts))))
        if transient_idx + tau_steps < len(ys):
            y_delayed = ys[transient_idx:-tau_steps]
            y_current = ys[transient_idx + tau_steps:]
            axes[1].plot(y_delayed, y_current, 'b-', linewidth=0.3, alpha=0.6)
        axes[1].set_xlabel('y(t - τ)', fontsize=12)
        axes[1].set_ylabel('y(t)', fontsize=12)
        axes[1].set_title('Phase Portrait', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Stats
        variance = float(jnp.var(ys[transient_idx:]))
        stats = f"**Solution Stats:**\n- Range: [{float(ys.min()):.4f}, {float(ys.max()):.4f}]\n- Variance: {variance:.4f}\n- Final value: {float(ys[-1]):.4f}"
        
        return fig, stats
        
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"Error: {str(e)}", ha='center', va='center', fontsize=12)
        ax.axis('off')
        return fig, f"**Error:** {str(e)}"


# Create Gradio interface
with gr.Blocks(title="Mackey-Glass Equation") as demo:
    gr.Markdown("""
    # 🌀 Mackey-Glass Equation Explorer
    
    Explore the chaotic dynamics of the Mackey-Glass delay differential equation:
    
    $$y'(t) = \\frac{\\beta \\cdot y(t-\\tau)}{1 + y(t-\\tau)^n} - \\gamma \\cdot y(t)$$
    
    Classic chaotic parameters: β=0.2, γ=0.1, τ=17, n=10
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Parameters")
            beta = gr.Slider(0.1, 0.5, value=0.2, step=0.01, label="β (feedback strength)")
            gamma = gr.Slider(0.05, 0.2, value=0.1, step=0.01, label="γ (decay rate)")
            tau = gr.Slider(5, 30, value=17, step=1, label="τ (delay)")
            n = gr.Slider(5, 15, value=10, step=0.5, label="n (nonlinearity)")
            
            gr.Markdown("### Simulation")
            t_end = gr.Slider(100, 1000, value=500, step=50, label="Simulation time")
            y0 = gr.Slider(0.1, 2.0, value=0.5, step=0.1, label="Initial condition y₀")
            
            run_btn = gr.Button("🚀 Solve", variant="primary")
            
        with gr.Column(scale=2):
            plot_output = gr.Plot(label="Dynamics")
            stats_output = gr.Markdown()
    
    run_btn.click(
        create_plots,
        inputs=[beta, gamma, tau, n, t_end, y0],
        outputs=[plot_output, stats_output]
    )
    
    # Auto-run on load
    demo.load(
        create_plots,
        inputs=[beta, gamma, tau, n, t_end, y0],
        outputs=[plot_output, stats_output]
    )


if __name__ == "__main__":
    demo.launch()
