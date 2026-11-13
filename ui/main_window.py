import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from typing import Optional

from core.physics_engine import PhysicsEngine


class CelestialSimulatorUI:
    """
    Tkinter-based graphical user interface for the celestial mechanics simulator.
    Integrates interactive controls (Play/Pause, Reset, Speed) with a live Matplotlib
    orbital visualization driven by the PhysicsEngine backend.
    """

    def __init__(self, root: tk.Tk) -> None:
        """
        Initialize the main application window, physics engine backend, and UI components.

        Args:
            root (tk.Tk): The root Tkinter window instance.
        """
        self.root = root
        self.root.title("Planetary Orbit & Celestial Mechanics Simulator")
        self.root.geometry("1000x750")
        self.root.minsize(800, 600)

        # Initialize physics backend
        try:
            self.physics = PhysicsEngine(time_step=0.01)
        except Exception as e:
            messagebox.showerror("Initialization Error", f"Failed to initialize physics engine:\n{e}")
            self.root.destroy()
            return

        # UI state variables
        self.is_running = True
        self.speed_multiplier = 1.0

        # Build UI layout
        self._create_control_panel()
        self._create_visualization_canvas()

        # Start the real-time animation loop (~30 FPS)
        self.update_simulation_loop()

    def _create_control_panel(self) -> None:
        """Create and position simulation control widgets (buttons, speed sliders)."""
        control_frame = ttk.LabelFrame(self.root, text="Simulation Control Panel", padding=12)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=15)

        # Play / Pause Toggle Button
        self.btn_toggle = ttk.Button(control_frame, text="Pause", command=self.toggle_simulation)
        self.btn_toggle.pack(side=tk.LEFT, padx=5)

        # Reset Simulation Button
        btn_reset = ttk.Button(control_frame, text="Reset System", command=self.reset_simulation)
        btn_reset.pack(side=tk.LEFT, padx=5)

        # Separator
        ttk.Separator(control_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=15)

        # Speed Multiplier Control
        ttk.Label(control_frame, text="Simulation Speed:").pack(side=tk.LEFT, padx=(5, 5))
        self.speed_slider = ttk.Scale(
            control_frame, from_=0.1, to=5.0, value=1.0,
            orient=tk.HORIZONTAL, command=self.update_speed
        )
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        # Speed Value Label display
        self.speed_label = ttk.Label(control_frame, text="1.0x", width=6)
        self.speed_label.pack(side=tk.LEFT, padx=5)

    def _create_visualization_canvas(self) -> None:
        """Initialize the Matplotlib figure canvas and embed it into the Tkinter window."""
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.ax.set_xlim(-2.0, 2.0)
        self.ax.set_ylim(-2.0, 2.0)
        self.ax.set_aspect('equal')

        # Configure cosmic dark theme styling
        self.ax.set_facecolor('#0d0d1a')
        self.fig.patch.set_facecolor('#181825')
        self.ax.tick_params(colors='white', labelcolor='white')
        for spine in self.ax.spines.values():
            spine.set_edgecolor('#454568')

        # self.ax.set_title("Multi-Phase Celestial System Simulation", color='white', fontsize=13, pad=12)
        self.ax.set_xlabel("AU", color='white', fontsize=10)
        self.ax.set_ylabel("AU", color='white', fontsize=10)

        # Initialize scatter/line handles for system bodies
        # Body 0: Central Star, Body 1: Planet, Body 2: Secondary Light Source
        self.star_plot, = self.ax.plot([], [], marker='o', markersize=10, color='#ffd700', label='Central Star')
        self.planet_plot, = self.ax.plot([], [], marker='o', markersize=5, color='#00ffff', label='Habitable Planet')
        self.moon_plot, = self.ax.plot([], [], marker='o', markersize=2, color='#ff7b72', label='Secondary Light Source')

        self.ax.legend(loc='upper right', facecolor='#22223b', edgecolor='#454568', labelcolor='white')

        # Embed canvas in Tkinter layout
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))

    def toggle_simulation(self) -> None:
        """Toggle the simulation running state between active and paused."""
        self.is_running = not self.is_running
        self.btn_toggle.config(text="Pause" if self.is_running else "Resume")

    def reset_simulation(self) -> None:
        """Reset the physics backend to initial conditions and reset UI states."""
        try:
            self.physics.reset()
            self.speed_slider.set(1.0)
            self.speed_multiplier = 1.0
            self.speed_label.config(text="1.0x")
            if not self.is_running:
                self.toggle_simulation()
        except Exception as e:
            messagebox.showerror("Reset Error", f"Failed to reset simulation:\n{e}")

    def update_speed(self, val: str) -> None:
        """
        Handle speed slider value changes.

        Args:
            val (str): Current string value from the ttk.Scale widget.
        """
        self.speed_multiplier = float(val)
        self.speed_label.config(text=f"{self.speed_multiplier:.1f}x")

    def update_simulation_loop(self) -> None:
        """
        Main animation loop: Steps the REBOUND physics engine forward,
        fetches updated coordinates, and redraws the Matplotlib canvas (~30 FPS).
        """
        if self.is_running:
            try:
                # Advance simulation by one step scaled by speed multiplier
                self.physics.step(multiplier=self.speed_multiplier)

                # Fetch updated 3D coordinates from physics wrapper
                positions = self.physics.get_positions()

                if len(positions) >= 3:
                    # Unpack coordinates for Star (0), Planet (1), and Light Source (2)
                    sx, sy, _ = positions[0]
                    px, py, _ = positions[1]
                    mx, my, _ = positions[2]

                    # Update plot coordinates
                    self.star_plot.set_data([sx], [sy])
                    self.planet_plot.set_data([px], [py])
                    self.moon_plot.set_data([mx], [my])

                    # Redraw canvas efficiently
                    self.canvas.draw_idle()
            except Exception as e:
                print(f"Simulation runtime warning: {e}")

        # Schedule next frame update (~33ms delay for ~30 FPS)
        self.root.after(33, self.update_simulation_loop)


if __name__ == "__main__":
    root = tk.Tk()
    app = CelestialSimulatorUI(root)
    root.mainloop()