import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core.physics_engine import PhysicsEngine


class CelestialSimulatorUI:
    """
    Tkinter-based graphical user interface for the celestial mechanics simulator.
    Includes dual side-by-side views, 10ms frame loop, day/s speed metrics,
    and a live timeline/progress counter for simulation time.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Planetary Orbit & Celestial Mechanics Simulator")
        self.root.geometry("1350x780")
        self.root.minsize(1000, 600)

        # Initialize physics backend (default dt = 1/365 year = 1 day)
        try:
            self.physics = PhysicsEngine(time_step=1.0 / 365.0)
        except Exception as e:
            messagebox.showerror("Initialization Error", f"Failed to initialize physics engine:\n{e}")
            self.root.destroy()
            return

        # UI state variables
        self.is_running = True
        self.speed_multiplier = 1.0
        self.zoom_radius = 0.006  # Local zoom half-width in AU

        # Build UI layout
        self._create_control_panel()
        self._create_timeline_panel()
        self._create_dual_visualization_canvas()

        # Start the real-time animation loop (10ms delay target)
        self.update_simulation_loop()

    def _create_control_panel(self) -> None:
        """Create and position simulation control widgets (buttons, speed sliders)."""
        control_frame = ttk.LabelFrame(self.root, text="Simulation Control Panel", padding=12)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=(10, 5))

        # Play / Pause Toggle Button
        self.btn_toggle = ttk.Button(control_frame, text="Pause", command=self.toggle_simulation)
        self.btn_toggle.pack(side=tk.LEFT, padx=5)

        # Reset Simulation Button
        btn_reset = ttk.Button(control_frame, text="Reset System", command=self.reset_simulation)
        btn_reset.pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=15)

        # Speed Multiplier Control
        ttk.Label(control_frame, text="Simulation Speed:").pack(side=tk.LEFT, padx=(5, 5))
        self.speed_slider = ttk.Scale(
            control_frame, from_=0.1, to=5.0, value=1.0,
            orient=tk.HORIZONTAL, command=self.update_speed
        )
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        # Speed label in day/s units
        self.speed_label = ttk.Label(control_frame, text="1.0 day/s", width=10)
        self.speed_label.pack(side=tk.LEFT, padx=5)

    def _create_timeline_panel(self) -> None:
        """Create a timeline tracking panel showing elapsed text counters and annual progress bar."""
        timeline_frame = ttk.LabelFrame(self.root, text="Simulation Timeline & Progress", padding=10)
        timeline_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=(0, 10))

        # Configure internal grid layout for text readout and progress bar
        timeline_frame.columnconfigure(1, weight=1)

        # Elapsed Time Text Label
        self.time_text_label = ttk.Label(
            timeline_frame,
            text="Elapsed Time: Year 1 | Day 1 (Total: 0 days)",
            font=("Segoe UI", 10, "bold")
        )
        self.time_text_label.grid(row=0, column=0, columnspan=2, sticky=tk.W, padx=5, pady=(0, 6))

        # Progress Bar Label
        ttk.Label(timeline_frame, text="Current Year Progress:").grid(row=1, column=0, sticky=tk.W, padx=5)

        # Progress Bar (0 to 100 percentage range)
        self.year_progress_bar = ttk.Progressbar(
            timeline_frame,
            orient=tk.HORIZONTAL,
            length=400,
            mode="determinate",
            maximum=100.0
        )
        self.year_progress_bar.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=10, pady=2)

        # Percentage numeric indicator next to progress bar
        self.progress_pct_label = ttk.Label(timeline_frame, text="0.0%", width=6)
        self.progress_pct_label.grid(row=1, column=2, sticky=tk.E, padx=5)

    def _create_dual_visualization_canvas(self) -> None:
        """Initialize side-by-side Matplotlib subplots and embed them into Tkinter."""
        self.fig, (self.ax_system, self.ax_planet) = plt.subplots(1, 2, figsize=(13, 5.5))
        self.fig.patch.set_facecolor('#181825')
        self.fig.subplots_adjust(wspace=0.25, left=0.06, right=0.96, top=0.90, bottom=0.12)

        # --- LEFT SUBPLOT: Heliocentric Star System View ---
        self._style_axes(self.ax_system, "Heliocentric Star System View", border_color='#454568')
        self.ax_system.set_xlim(-1.4, 1.4)
        self.ax_system.set_ylim(-1.4, 1.4)
        self.ax_system.set_xlabel("X Position (AU)", color='white', fontsize=9)
        self.ax_system.set_ylabel("Y Position (AU)", color='white', fontsize=9)

        self.sys_star_plot, = self.ax_system.plot([], [], marker='o', markersize=16, color='#ffd700', linestyle='None',
                                                  label='Central Star')
        self.sys_planet_plot, = self.ax_system.plot([], [], marker='o', markersize=8, color='#00ffff', linestyle='None',
                                                    label='Planet')
        self.sys_moon_plot, = self.ax_system.plot([], [], marker='o', markersize=4, color='#ff7b72', linestyle='None',
                                                  label='Moon / Light Source')
        self.ax_system.legend(loc='upper right', facecolor='#22223b', edgecolor='#454568', labelcolor='white',
                              fontsize=8)

        # --- RIGHT SUBPLOT: Planet-Centric Neighborhood View ---
        self._style_axes(self.ax_planet, "Planet-Centric View (Star Pinned to Edge)", border_color='#ff7b72')
        self.ax_planet.set_xlim(-self.zoom_radius, self.zoom_radius)
        self.ax_planet.set_ylim(-self.zoom_radius, self.zoom_radius)
        self.ax_planet.set_xlabel("Relative ΔX (AU)", color='white', fontsize=9)
        self.ax_planet.set_ylabel("Relative ΔY (AU)", color='white', fontsize=9)

        self.local_planet_plot, = self.ax_planet.plot([0], [0], marker='o', markersize=14, color='#00ffff',
                                                      linestyle='None', label='Habitable Planet')
        self.local_moon_plot, = self.ax_planet.plot([], [], marker='o', markersize=7, color='#ff7b72', linestyle='None',
                                                    label='Moon / Light Source')

        # Star indicator pinned precisely to the plot edge boundary (markersize=10)
        self.edge_star_marker, = self.ax_planet.plot([], [], marker='*', markersize=10, color='#ffd700',
                                                     linestyle='None', label='Star Direction')

        self.ax_planet.legend(loc='upper right', facecolor='#22223b', edgecolor='#ff7b72', labelcolor='white',
                              fontsize=8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))

    def _style_axes(self, ax: plt.Axes, title: str, border_color: str) -> None:
        """Apply consistent dark-theme styling to a Matplotlib Axes object."""
        ax.set_aspect('equal')
        ax.set_facecolor('#0d0d1a')
        ax.tick_params(colors='white', labelcolor='white', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
        ax.set_title(title, color='white', fontsize=11, pad=10)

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
            self.speed_label.config(text="1.0 day/s")
            self._update_timeline_display()
            if not self.is_running:
                self.toggle_simulation()
        except Exception as e:
            messagebox.showerror("Reset Error", f"Failed to reset simulation:\n{e}")

    def update_speed(self, val: str) -> None:
        """Handle speed slider value changes."""
        self.speed_multiplier = float(val)
        self.speed_label.config(text=f"{self.speed_multiplier:.1f} day/s")

    def _update_timeline_display(self) -> None:
        """Compute current simulation time metrics and update timeline text & progress bar widgets."""
        sim_time_years = self.physics.sim.t  # Time elapsed in years

        # Calculate total elapsed days and breakdown into years and days
        total_days = int(round(sim_time_years * 365.0))
        current_year = (total_days // 365) + 1
        day_of_year = (total_days % 365) + 1

        # Calculate progress percentage through the current year (0% to 100%)
        year_fraction = sim_time_years % 1.0
        progress_pct = year_fraction * 100.0

        # Update text labels
        self.time_text_label.config(
            text=f"Elapsed Time: Year {current_year} | Day {day_of_year} of 365 (Total: {total_days} days)"
        )
        self.year_progress_bar["value"] = progress_pct
        self.progress_pct_label.config(text=f"{progress_pct:.1f}%")

    def _update_planet_centric_panel(self, sx: float, sy: float, px: float, py: float, mx: float, my: float) -> None:
        """Update planet-centric subplot with relative moon coords and edge-pinned star."""
        rel_mx = mx - px
        rel_my = my - py
        self.local_moon_plot.set_data([rel_mx], [rel_my])

        dir_x = sx - px
        dir_y = sy - py
        dist = np.hypot(dir_x, dir_y)

        if dist > 0:
            ux = dir_x / dist
            uy = dir_y / dist

            margin_radius = self.zoom_radius * 0.97

            scale_x = abs(margin_radius / ux) if ux != 0 else float('inf')
            scale_y = abs(margin_radius / uy) if uy != 0 else float('inf')
            scale = min(scale_x, scale_y)

            edge_x = ux * scale
            edge_y = uy * scale

            self.edge_star_marker.set_data([edge_x], [edge_y])

    def update_simulation_loop(self) -> None:
        """Main animation loop stepping REBOUND, updating timeline counters, and refreshing canvas."""
        if self.is_running:
            try:
                self.physics.step(multiplier=self.speed_multiplier)
                positions = self.physics.get_positions()

                if len(positions) >= 3:
                    sx, sy, _ = positions[0]
                    px, py, _ = positions[1]
                    mx, my, _ = positions[2]

                    # 1. Update Left Panel (System View)
                    self.sys_star_plot.set_data([sx], [sy])
                    self.sys_planet_plot.set_data([px], [py])
                    self.sys_moon_plot.set_data([mx], [my])

                    # 2. Update Right Panel (Planet-Centric View)
                    self._update_planet_centric_panel(sx, sy, px, py, mx, my)

                    # 3. Update Timeline & Progress Bar
                    self._update_timeline_display()

                    # Render updated frame
                    self.canvas.draw_idle()
            except Exception as e:
                print(f"Simulation runtime warning: {e}")

        # Root delay explicitly set to 10 ms
        self.root.after(10, self.update_simulation_loop)


if __name__ == "__main__":
    root = tk.Tk()
    app = CelestialSimulatorUI(root)
    root.mainloop()