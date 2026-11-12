import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np


class CelestialSimulatorApp:
    """
    Main application class for the celestial mechanics simulator demo.
    Integrates a Tkinter control panel with a live Matplotlib orbital plot.
    """

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Celestial Mechanics Simulator - Demo")
        self.root.geometry("900x700")

        # Simulation state variables
        self.is_running = True
        self.time_step = 0.0
        self.speed_multiplier = 1.0

        # Orbital parameters for demonstration (radii and angular velocities)
        self.planet_orbit_radius = 5.0
        self.moon_orbit_radius = 1.5
        self.omega_planet = 0.05
        self.omega_moon = 0.2

        # Initialize UI components
        self._create_control_panel()
        self._create_visualization_canvas()

        # Start the simulation update loop
        self.update_simulation()

    def _create_control_panel(self) -> None:
        """Create and configure the control panel widgets (buttons, sliders)."""
        control_frame = ttk.LabelFrame(self.root, text="Simulation Controls", padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        # Play / Pause button
        self.btn_toggle = ttk.Button(control_frame, text="Pause", command=self.toggle_simulation)
        self.btn_toggle.pack(side=tk.LEFT, padx=5)

        # Reset button
        btn_reset = ttk.Button(control_frame, text="Reset", command=self.reset_simulation)
        btn_reset.pack(side=tk.LEFT, padx=5)

        # Speed multiplier slider
        ttk.Label(control_frame, text="Speed:").pack(side=tk.LEFT, padx=(20, 5))
        self.speed_slider = ttk.Scale(
            control_frame, from_=0.1, to=3.0, value=1.0,
            orient=tk.HORIZONTAL, command=self.update_speed
        )
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

    def _create_visualization_canvas(self) -> None:
        """Initialize the Matplotlib figure and embed it into the Tkinter window."""
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.ax.set_xlim(-8, 8)
        self.ax.set_ylim(-8, 8)
        self.ax.set_aspect('equal')
        self.ax.set_facecolor('#0b0b19')
        self.fig.patch.set_facecolor('#1e1e2f')

        self.ax.tick_params(colors='white')
        for spine in self.ax.spines.values():
            spine.set_edgecolor('white')

        self.ax.set_title("Multi-Body Orbital System Demo", color='white', fontsize=12, pad=10)

        # Plot elements for Star, Planet, and Moon
        self.star_plot, = self.ax.plot([0], [0], marker='o', markersize=16, color='gold', label='Central Star')
        self.planet_plot, = self.ax.plot([], [], marker='o', markersize=8, color='cyan', label='Planet')
        self.moon_plot, = self.ax.plot([], [], marker='o', markersize=4, color='silver', label='Moon / Light Source')

        self.ax.legend(loc='upper right', facecolor='#2e2e3e', edgecolor='none', labelcolor='white')

        # Embed canvas in Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

    def toggle_simulation(self) -> None:
        """Toggle the running state of the simulation between play and pause."""
        self.is_running = not self.is_running
        self.btn_toggle.config(text="Pause" if self.is_running else "Resume")

    def reset_simulation(self) -> None:
        """Reset the simulation time step and UI states to initial conditions."""
        self.time_step = 0.0
        self.speed_slider.set(1.0)
        self.speed_multiplier = 1.0
        if not self.is_running:
            self.toggle_simulation()

    def update_speed(self, val: str) -> None:
        """Update the simulation speed multiplier based on slider input."""
        self.speed_multiplier = float(val)

    def update_simulation(self) -> None:
        """Main simulation loop: computes orbital positions and updates canvas at ~30 FPS."""
        if self.is_running:
            # Advance simulation time step
            self.time_step += 0.05 * self.speed_multiplier

            # Compute analytical orbital coordinates (to be replaced by Rebound physics engine)
            planet_x = self.planet_orbit_radius * np.cos(self.omega_planet * self.time_step)
            planet_y = self.planet_orbit_radius * np.sin(self.omega_planet * self.time_step)

            moon_x = planet_x + self.moon_orbit_radius * np.cos(self.omega_moon * self.time_step)
            moon_y = planet_y + self.moon_orbit_radius * np.sin(self.omega_moon * self.time_step)

            # Update plot data points
            self.planet_plot.set_data([planet_x], [planet_y])
            self.moon_plot.set_data([moon_x], [moon_y])

            # Refresh canvas render
            self.canvas.draw()

        # Schedule the next frame update (~33ms for ~30 FPS)
        self.root.after(33, self.update_simulation)


if __name__ == "__main__":
    root = tk.Tk()
    app = CelestialSimulatorApp(root)
    root.mainloop()