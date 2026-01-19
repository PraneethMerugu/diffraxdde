"""
Gradio Frontend: Hutchinson's Delay Logistic Equation

Interactive visualization of population dynamics:
    y'(t) = r * y(t) * (1 - y(t-τ) / K)
"""

import gradio as gr
import jax
import jax.numpy as jnp
import diffrax
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import sys
import os

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffraxdde import ddeint


def solve_hutchinson(r, K, tau, y0, t_end):
    """Solve Hutchinson's delay logistic equation."""
    
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return r * y * (1 - y_tau / K)
    
    y0_arr = jnp.array([y0])
    initial_history = lambda t: jnp.array([y0])
    
    term = diffrax.ODETerm(vector_field)
    ts = jnp.linspace(0, t_end, int(t_end * 20) + 1)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=float(t_end), y0=y0_arr,
        initial_history=initial_history,
        dt0=0.05,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=int(t_end * 100),
    )
    
    return sol.ts, sol.ys.flatten()


def create_plots(r, K, tau, y0, t_end, compare_delays):
    """Generate population dynamics plots."""
    try:
        ts, ys = solve_hutchinson(r, K, tau, y0, t_end)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Main time series
        axes[0].plot(ts, ys, 'b-', linewidth=1.5, label=f'τ = {tau}')
        axes[0].axhline(y=K, color='r', linestyle='--', linewidth=2, label=f'Equilibrium K={K}')
        axes[0].set_xlabel('Time', fontsize=12)
        axes[0].set_ylabel('Population y(t)', fontsize=12)
        axes[0].set_title("Hutchinson's Delay Logistic Equation", fontsize=14)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(bottom=0)
        
        # Compare delays
        if compare_delays:
            delays = [tau * 0.5, tau, tau * 1.5, tau * 2]
            for tau_val in delays:
                _, ys_tau = solve_hutchinson(r, K, tau_val, y0, t_end)
                axes[1].plot(ts, ys_tau, linewidth=1.5, label=f'τ = {tau_val:.1f}')
            axes[1].axhline(y=K, color='k', linestyle='--', alpha=0.5)
            axes[1].set_xlabel('Time', fontsize=12)
            axes[1].set_ylabel('Population y(t)', fontsize=12)
            axes[1].set_title('Effect of Delay on Dynamics', fontsize=14)
            axes[1].legend(fontsize=9)
            axes[1].grid(True, alpha=0.3)
            axes[1].set_ylim(bottom=0)
        else:
            axes[1].axis('off')
            axes[1].text(0.5, 0.5, 'Enable "Compare Delays" to see multiple solutions', 
                        ha='center', va='center', fontsize=12, alpha=0.5)
        
        plt.tight_layout()
        
        # Analysis
        r_tau = r * tau
        stability = "Oscillatory" if r_tau > 1.57 else "Stable"
        stats = f"""**Analysis:**
- rτ = {r_tau:.2f} (oscillatory if > π/2 ≈ 1.57)
- Behavior: **{stability}**
- Solution range: [{float(ys.min()):.2f}, {float(ys.max()):.2f}]
- Final value: {float(ys[-1]):.2f}"""
        
        return fig, stats
        
    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"Error: {str(e)}", ha='center', va='center')
        ax.axis('off')
        return fig, f"**Error:** {str(e)}"


with gr.Blocks(title="Hutchinson Equation") as demo:
    gr.Markdown("""
    # 🌱 Hutchinson's Delay Logistic Equation
    
    Model population dynamics with maturation delay:
    
    $$y'(t) = r \\cdot y(t) \\cdot \\left(1 - \\frac{y(t-\\tau)}{K}\\right)$$
    
    When rτ > π/2 ≈ 1.57, the solution oscillates around equilibrium K.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Biological Parameters")
            r = gr.Slider(0.5, 3.0, value=1.0, step=0.1, label="r (growth rate)")
            K = gr.Slider(5, 50, value=10, step=1, label="K (carrying capacity)")
            tau = gr.Slider(0.5, 5.0, value=2.0, step=0.1, label="τ (maturation delay)")
            y0 = gr.Slider(0.1, 20, value=0.5, step=0.1, label="Initial population y₀")
            
            gr.Markdown("### Simulation")
            t_end = gr.Slider(20, 200, value=50, step=10, label="Simulation time")
            compare = gr.Checkbox(value=True, label="Compare delays")
            
            run_btn = gr.Button("🚀 Solve", variant="primary")
            
        with gr.Column(scale=2):
            plot_output = gr.Plot(label="Population Dynamics")
            stats_output = gr.Markdown()
    
    run_btn.click(
        create_plots,
        inputs=[r, K, tau, y0, t_end, compare],
        outputs=[plot_output, stats_output]
    )
    
    demo.load(
        create_plots,
        inputs=[r, K, tau, y0, t_end, compare],
        outputs=[plot_output, stats_output]
    )


if __name__ == "__main__":
    demo.launch()
