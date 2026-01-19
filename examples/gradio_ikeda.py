"""
Gradio Frontend: Ikeda Delay Equation

Interactive visualization of nonlinear optics chaos:
    y'(t) = -γ * y(t) + β * sin(y(t-τ))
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


def solve_ikeda(gamma, beta, tau, y0, t_end):
    """Solve the Ikeda delay equation."""
    
    def vector_field(t, y, args):
        history = args['history']
        y_tau = history.evaluate(t - tau)
        return -gamma * y + beta * jnp.sin(y_tau)
    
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


def create_plots(gamma, beta, tau, y0, t_end, show_bifurcation):
    """Generate Ikeda dynamics plots."""
    try:
        ts, ys = solve_ikeda(gamma, beta, tau, y0, t_end)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Time series
        skip = len(ts) // 10
        axes[0, 0].plot(ts[skip:], ys[skip:], 'b-', linewidth=0.5)
        axes[0, 0].set_xlabel('Time', fontsize=11)
        axes[0, 0].set_ylabel('y(t)', fontsize=11)
        axes[0, 0].set_title('Time Series (after transient)', fontsize=13)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Phase portrait
        tau_steps = max(1, int(tau / (t_end / len(ts))))
        if skip + tau_steps < len(ys):
            y_delayed = ys[skip:-tau_steps]
            y_current = ys[skip + tau_steps:]
            axes[0, 1].plot(y_delayed, y_current, 'b-', linewidth=0.3, alpha=0.6)
        axes[0, 1].set_xlabel('y(t - τ)', fontsize=11)
        axes[0, 1].set_ylabel('y(t)', fontsize=11)
        axes[0, 1].set_title('Phase Portrait', fontsize=13)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Bifurcation: varying beta
        if show_bifurcation:
            betas = [beta * 0.5, beta * 0.75, beta, beta * 1.25]
            for b in betas:
                _, ys_b = solve_ikeda(gamma, b, tau, y0, t_end)
                axes[1, 0].plot(ts[skip:], ys_b[skip:], linewidth=0.5, label=f'β={b:.1f}')
            axes[1, 0].set_xlabel('Time', fontsize=11)
            axes[1, 0].set_ylabel('y(t)', fontsize=11)
            axes[1, 0].set_title('Effect of Feedback Strength β', fontsize=13)
            axes[1, 0].legend(fontsize=9)
            axes[1, 0].grid(True, alpha=0.3)
            
            # Varying tau
            taus = [tau * 0.5, tau * 0.75, tau, tau * 1.5]
            for t_val in taus:
                _, ys_t = solve_ikeda(gamma, beta, t_val, y0, t_end)
                axes[1, 1].plot(ts[skip:], ys_t[skip:], linewidth=0.5, label=f'τ={t_val:.1f}')
            axes[1, 1].set_xlabel('Time', fontsize=11)
            axes[1, 1].set_ylabel('y(t)', fontsize=11)
            axes[1, 1].set_title('Effect of Delay τ', fontsize=13)
            axes[1, 1].legend(fontsize=9)
            axes[1, 1].grid(True, alpha=0.3)
        else:
            for ax in [axes[1, 0], axes[1, 1]]:
                ax.axis('off')
                ax.text(0.5, 0.5, 'Enable bifurcation analysis', ha='center', alpha=0.5)
        
        plt.tight_layout()
        
        ratio = beta / gamma
        behavior = "Chaotic" if ratio > 2 and tau > 1 else "Periodic" if ratio > 1 else "Fixed point"
        stats = f"""**Ikeda Dynamics:**
- β/γ = {ratio:.2f}
- Predicted behavior: **{behavior}**
- Solution range: [{float(ys.min()):.3f}, {float(ys.max()):.3f}]"""
        
        return fig, stats
        
    except Exception as e:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, f"Error: {str(e)}", ha='center', va='center')
        ax.axis('off')
        return fig, f"**Error:** {str(e)}"


with gr.Blocks(title="Ikeda Equation") as demo:
    gr.Markdown("""
    # 💡 Ikeda Delay Equation
    
    Model optical ring cavity dynamics:
    
    $$y'(t) = -\\gamma \\cdot y(t) + \\beta \\cdot \\sin(y(t-\\tau))$$
    
    For β/γ > 1 with sufficient delay, chaotic behavior emerges.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Optical Parameters")
            gamma = gr.Slider(0.5, 2.0, value=1.0, step=0.1, label="γ (damping)")
            beta = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="β (feedback)")
            tau = gr.Slider(0.5, 5.0, value=2.0, step=0.25, label="τ (round-trip delay)")
            y0 = gr.Slider(0.0, 3.0, value=0.1, step=0.1, label="Initial condition y₀")
            
            gr.Markdown("### Simulation")
            t_end = gr.Slider(50, 300, value=100, step=25, label="Simulation time")
            bifurc = gr.Checkbox(value=True, label="Show bifurcation analysis")
            
            run_btn = gr.Button("🚀 Solve", variant="primary")
            
        with gr.Column(scale=2):
            plot_output = gr.Plot(label="Optical Dynamics")
            stats_output = gr.Markdown()
    
    run_btn.click(
        create_plots,
        inputs=[gamma, beta, tau, y0, t_end, bifurc],
        outputs=[plot_output, stats_output]
    )
    
    demo.load(
        create_plots,
        inputs=[gamma, beta, tau, y0, t_end, bifurc],
        outputs=[plot_output, stats_output]
    )


if __name__ == "__main__":
    demo.launch()
