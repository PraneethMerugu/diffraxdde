"""
Gradio Frontend: Two-Neuron Delay-Coupled System

Interactive visualization of neural synchronization:
    x'(t) = -x(t) + tanh(a * y(t-τ))
    y'(t) = -y(t) + tanh(a * x(t-τ))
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


def solve_neurons(a, tau, x0, y0, t_end):
    """Solve the two-neuron delay-coupled system."""
    
    def vector_field(t, state, args):
        history = args['history']
        state_tau = history.evaluate(t - tau)
        
        x, y = state[0], state[1]
        x_tau, y_tau = state_tau[0], state_tau[1]
        
        dx = -x + jnp.tanh(a * y_tau)
        dy = -y + jnp.tanh(a * x_tau)
        
        return jnp.array([dx, dy])
    
    state0 = jnp.array([x0, y0])
    initial_history = lambda t: jnp.array([x0, y0])
    
    term = diffrax.ODETerm(vector_field)
    ts = jnp.linspace(0, t_end, int(t_end * 20) + 1)
    
    sol = ddeint(
        term, diffrax.Tsit5(),
        t0=0.0, t1=float(t_end), y0=state0,
        initial_history=initial_history,
        dt0=0.05,
        saveat=diffrax.SaveAt(ts=ts),
        max_steps=int(t_end * 100),
    )
    
    return sol.ts, sol.ys[:, 0], sol.ys[:, 1]


def create_plots(a, tau, x0, y0, t_end, compare_coupling):
    """Generate neural dynamics plots."""
    try:
        ts, xs, ys = solve_neurons(a, tau, x0, y0, t_end)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Time series
        axes[0, 0].plot(ts, xs, 'b-', linewidth=1.5, label='x(t) - Neuron 1')
        axes[0, 0].plot(ts, ys, 'r-', linewidth=1.5, label='y(t) - Neuron 2')
        axes[0, 0].set_xlabel('Time', fontsize=11)
        axes[0, 0].set_ylabel('Activity', fontsize=11)
        axes[0, 0].set_title('Neural Activity', fontsize=13)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Phase portrait
        skip = len(ts) // 10
        axes[0, 1].plot(xs[skip:], ys[skip:], 'purple', linewidth=0.8, alpha=0.7)
        axes[0, 1].plot(xs[skip], ys[skip], 'go', markersize=8, label='Start')
        axes[0, 1].plot(xs[-1], ys[-1], 'ro', markersize=8, label='End')
        axes[0, 1].plot([-1, 1], [-1, 1], 'k--', alpha=0.3, label='x=y (sync)')
        axes[0, 1].set_xlabel('x(t)', fontsize=11)
        axes[0, 1].set_ylabel('y(t)', fontsize=11)
        axes[0, 1].set_title('Phase Portrait', fontsize=13)
        axes[0, 1].legend(fontsize=9)
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_xlim(-1.2, 1.2)
        axes[0, 1].set_ylim(-1.2, 1.2)
        
        # Synchronization error
        sync_error = xs - ys
        axes[1, 0].plot(ts, sync_error, 'g-', linewidth=1.5)
        axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('Time', fontsize=11)
        axes[1, 0].set_ylabel('x(t) - y(t)', fontsize=11)
        axes[1, 0].set_title('Synchronization Error', fontsize=13)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Compare coupling strengths
        if compare_coupling:
            couplings = [a * 0.5, a, a * 1.5, a * 2]
            for a_val in couplings:
                _, xs_a, _ = solve_neurons(a_val, tau, x0, y0, t_end)
                axes[1, 1].plot(ts, xs_a, linewidth=1, label=f'a={a_val:.1f}')
            axes[1, 1].set_xlabel('Time', fontsize=11)
            axes[1, 1].set_ylabel('x(t)', fontsize=11)
            axes[1, 1].set_title('Effect of Coupling Strength', fontsize=13)
            axes[1, 1].legend(fontsize=9)
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].axis('off')
            axes[1, 1].text(0.5, 0.5, 'Enable coupling comparison', ha='center', alpha=0.5)
        
        plt.tight_layout()
        
        # Analysis
        final_sync = float(jnp.abs(xs[-1] - ys[-1]))
        sync_status = "Synchronized" if final_sync < 0.01 else "Asymmetric"
        stats = f"""**Neural Network Analysis:**
- Coupling strength: a = {a}
- Final states: x = {float(xs[-1]):.4f}, y = {float(ys[-1]):.4f}
- Synchronization error: {final_sync:.4e}
- Status: **{sync_status}**"""
        
        return fig, stats
        
    except Exception as e:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, f"Error: {str(e)}", ha='center', va='center')
        ax.axis('off')
        return fig, f"**Error:** {str(e)}"


with gr.Blocks(title="Coupled Neurons") as demo:
    gr.Markdown("""
    # 🧠 Two-Neuron Delay-Coupled System
    
    Explore neural synchronization with delayed coupling:
    
    $$x'(t) = -x(t) + \\tanh(a \\cdot y(t-\\tau))$$
    $$y'(t) = -y(t) + \\tanh(a \\cdot x(t-\\tau))$$
    
    The neurons can synchronize, anti-synchronize, or exhibit complex dynamics.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Network Parameters")
            a = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="a (coupling strength)")
            tau = gr.Slider(0.1, 3.0, value=1.0, step=0.1, label="τ (signal delay)")
            
            gr.Markdown("### Initial Conditions")
            x0 = gr.Slider(-1.0, 1.0, value=0.1, step=0.05, label="x₀ (Neuron 1)")
            y0 = gr.Slider(-1.0, 1.0, value=0.2, step=0.05, label="y₀ (Neuron 2)")
            
            gr.Markdown("### Simulation")
            t_end = gr.Slider(20, 100, value=50, step=10, label="Simulation time")
            compare = gr.Checkbox(value=True, label="Compare coupling strengths")
            
            run_btn = gr.Button("🚀 Solve", variant="primary")
            
        with gr.Column(scale=2):
            plot_output = gr.Plot(label="Neural Dynamics")
            stats_output = gr.Markdown()
    
    run_btn.click(
        create_plots,
        inputs=[a, tau, x0, y0, t_end, compare],
        outputs=[plot_output, stats_output]
    )
    
    demo.load(
        create_plots,
        inputs=[a, tau, x0, y0, t_end, compare],
        outputs=[plot_output, stats_output]
    )


if __name__ == "__main__":
    demo.launch()
