import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core.physics_engine import PhysicsEngine


class CelestialSimulatorUI:
    """
    Tkinter-based graphical user interface for an adaptable celestial mechanics simulator.
    Features uniform +10% apapsis limit calculations, mass-based sizing, and automatic colormaps.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Adaptable N-Body Celestial Mechanics Simulator")
        self.root.geometry("1350x780")
        self.root.minsize(1000, 600)

        try:
            self.physics = PhysicsEngine(time_step=1.0 / 365.0)
        except Exception as e:
            messagebox.showerror("Initialization Error", f"Failed to initialize physics engine:\n{e}")
            self.root.destroy()
            return

        self.is_running = False
        self.speed_multiplier = 1.0
        self.zoom_radius = 1.0  # Initialized local zoom boundary

        self._create_control_panel()
        self._create_timeline_panel()
        self._create_dual_visualization_canvas()

        self._initialize_dynamic_plots()
        self.update_simulation_loop()

    def _create_control_panel(self) -> None:
        """Create and position simulation control widgets with Start/Stop and Reset time buttons."""
        control_frame = ttk.LabelFrame(self.root, text="Simulation Control Panel", padding=12)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=(10, 5))

        self.btn_toggle = ttk.Button(control_frame, text="Start", command=self.toggle_simulation)
        self.btn_toggle.pack(side=tk.LEFT, padx=5)

        btn_reset = ttk.Button(control_frame, text="Reset time", command=self.reset_simulation)
        btn_reset.pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=15)

        ttk.Label(control_frame, text="Simulation Speed:").pack(side=tk.LEFT, padx=(5, 5))
        self.speed_slider = ttk.Scale(
            control_frame, from_=0.1, to=5.0, value=1.0,
            orient=tk.HORIZONTAL, command=self.update_speed
        )
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        self.speed_label = ttk.Label(control_frame, text="1.0 day/s", width=10)
        self.speed_label.pack(side=tk.LEFT, padx=5)

    def _create_timeline_panel(self) -> None:
        """Create a timeline tracking panel showing elapsed text counters and annual progress bar."""
        timeline_frame = ttk.LabelFrame(self.root, text="Simulation Timeline & Progress", padding=10)
        timeline_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=(0, 10))

        timeline_frame.columnconfigure(1, weight=1)

        self.time_text_label = ttk.Label(
            timeline_frame,
            text="Elapsed Time: Year 1 | Day 1 (Total: 0 days)",
            font=("Segoe UI", 10, "bold")
        )
        self.time_text_label.grid(row=0, column=0, columnspan=2, sticky=tk.W, padx=5, pady=(0, 6))

        ttk.Label(timeline_frame, text="Current Year Progress:").grid(row=1, column=0, sticky=tk.W, padx=5)

        self.year_progress_bar = ttk.Progressbar(
            timeline_frame,
            orient=tk.HORIZONTAL,
            length=400,
            mode="determinate",
            maximum=100.0
        )
        self.year_progress_bar.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=10, pady=2)

        self.progress_pct_label = ttk.Label(timeline_frame, text="0.0%", width=6)
        self.progress_pct_label.grid(row=1, column=2, sticky=tk.E, padx=5)

    def _create_dual_visualization_canvas(self) -> None:
        """Initialize side-by-side Matplotlib subplots with neutral border colors and thin grid lines."""
        self.fig, (self.ax_system, self.ax_planet) = plt.subplots(1, 2, figsize=(13, 5.5))
        self.fig.patch.set_facecolor('#181825')
        self.fig.subplots_adjust(wspace=0.25, left=0.06, right=0.96, top=0.90, bottom=0.12)

        # --- LEFT SUBPLOT: System-Wide View ---
        self._style_axes(self.ax_system, "System-Wide Orbital View", border_color='#454568')
        self.ax_system.set_xlabel("X Position (AU)", color='white', fontsize=9)
        self.ax_system.set_ylabel("Y Position (AU)", color='white', fontsize=9)

        # --- RIGHT SUBPLOT: Local Neighborhood View (Neutral border color applied) ---
        self._style_axes(self.ax_planet, "Local Neighborhood View (Anchor Pinned to Edge)", border_color='#454568')
        self.ax_planet.set_xlabel("Relative ΔX (AU)", color='white', fontsize=9)
        self.ax_planet.set_ylabel("Relative ΔY (AU)", color='white', fontsize=9)

        self.local_center_plot, = self.ax_planet.plot([0], [0], marker='o', markersize=12, color='#00ffff',
                                                      linestyle='None', label='Primary Body')
        self.local_orbit_plot, = self.ax_planet.plot([], [], marker='o', markersize=6, color='#cccccc',
                                                     linestyle='None', label='Satellite / Moon')
        self.edge_anchor_marker, = self.ax_planet.plot([], [], marker='*', markersize=10, color='#ffd700',
                                                       linestyle='None', label='Anchor Direction')

        self.ax_planet.legend(loc='upper right', facecolor='#22223b', edgecolor='#454568', labelcolor='white',
                              fontsize=8)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=15, pady=(0, 15))

    def _calculate_marker_size(self, mass: float) -> float:
        """Calculate marker size based on mass: size = 14.0 + 1.5 * log10(mass)."""
        if mass <= 0:
            return 4.0
        size = 14.0 + 1.5 * np.log10(mass)
        return max(3.0, size)

    def _initialize_dynamic_plots(self) -> None:
        """
        Dynamically create plot line artists using automatic colormaps and compute plot limits
        ONCE upon initialization using orbital parameters (a and e) with a strict +10% apapsis margin.
        """
        while self.ax_system.lines:
            self.ax_system.lines[0].remove()

        self.sys_particle_plots = []
        cmap = plt.get_cmap('tab10')

        particles = self.physics.sim.particles
        num_particles = len(particles)
        config = getattr(self.physics, '_current_config', [])

        for i in range(num_particles):
            color = cmap(i / max(1, num_particles - 1))
            mass = particles[i].m
            marker_size = self._calculate_marker_size(mass)

            if i == 0:
                label = "Sun"
            elif i < len(config) and "primary" in config[i] and config[i]["primary"] is not None:
                label = f"Moon {i}"
            else:
                label = f"Planet {i}"

            line, = self.ax_system.plot([], [], marker='o', markersize=marker_size, color=color, linestyle='None',
                                        label=label)
            self.sys_particle_plots.append(line)

        self.ax_system.legend(loc='upper right', facecolor='#22223b', edgecolor='#454568', labelcolor='white',
                              fontsize=7, ncol=2)

        # --- 1. Calculate System-Wide Limits strictly as Max Apapsis + 10% ---
        max_sys_apapsis = 1.0
        apapses = []
        for i, cfg in enumerate(config):
            a = cfg.get("a", 0.0)
            e = cfg.get("e", 0.0)
            primary = cfg.get("primary", None)

            if i == 0 or primary is None or primary == 0:
                apapsis = a * (1.0 + e)
            else:
                primary_a = config[primary].get("a", 0.0)
                primary_e = config[primary].get("e", 0.0)
                apapsis = (primary_a * (1.0 + primary_e)) + (a * (1.0 + e))
            apapses.append(apapsis)

        if apapses:
            max_sys_apapsis = max(apapses)

        sys_limit = max_sys_apapsis * 1.10
        self.ax_system.set_xlim(-sys_limit, sys_limit)
        self.ax_system.set_ylim(-sys_limit, sys_limit)

        # --- 2. Calculate Local Neighborhood Limits strictly as Max Local Apapsis + 10% ---
        max_local_apapsis = 0.005
        local_apapses = []
        for cfg in config:
            if "primary" in cfg and cfg["primary"] is not None:
                sat_a = cfg.get("a", 0.003)
                sat_e = cfg.get("e", 0.0)
                local_apapses.append(sat_a * (1.0 + sat_e))

        if local_apapses:
            max_local_apapsis = max(local_apapses)

        local_limit = max_local_apapsis * 1.10
        self.ax_planet.set_xlim(-local_limit, local_limit)
        self.ax_planet.set_ylim(-local_limit, local_limit)
        self.zoom_radius = local_limit

        self._update_all_plots()

    def _style_axes(self, ax: plt.Axes, title: str, border_color: str) -> None:
        """Apply consistent dark-theme styling and thin grid lines to a Matplotlib Axes object."""
        ax.set_aspect('equal')
        ax.set_facecolor('#0d0d1a')
        ax.tick_params(colors='white', labelcolor='white', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
        ax.set_title(title, color='white', fontsize=11, pad=10)
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.3, color='#555577')

    def toggle_simulation(self) -> None:
        """Toggle simulation running state between active and paused."""
        self.is_running = not self.is_running
        self.btn_toggle.config(text="Stop" if self.is_running else "Start")
        self._update_timeline_display()

    def reset_simulation(self) -> None:
        """Reset physics backend to initial conditions, time to zero, and pause simulation."""
        try:
            self.physics.reset()
            self.speed_slider.set(1.0)
            self.speed_multiplier = 1.0
            self.speed_label.config(text="1.0 day/s")
            self.is_running = False
            self.btn_toggle.config(text="Start")
            self._initialize_dynamic_plots()
            self._update_timeline_display()
        except Exception as e:
            messagebox.showerror("Reset Error", f"Failed to reset simulation:\n{e}")

    def update_speed(self, val: str) -> None:
        """Handle speed slider value changes."""
        self.speed_multiplier = float(val)
        self.speed_label.config(text=f"{self.speed_multiplier:.1f} day/s")

    def _update_timeline_display(self) -> None:
        """Compute current simulation time metrics and update timeline text & progress bar widgets."""
        sim_time_years = self.physics.sim.t
        total_days = int(round(sim_time_years * 365.0))
        current_year = (total_days // 365) + 1
        day_of_year = (total_days % 365) + 1

        year_fraction = sim_time_years % 1.0
        progress_pct = year_fraction * 100.0

        self.time_text_label.config(
            text=f"Elapsed Time: Year {current_year} | Day {day_of_year} of 365 (Total: {total_days} days)"
        )
        self.year_progress_bar["value"] = progress_pct
        self.progress_pct_label.config(text=f"{progress_pct:.1f}%")

    def _update_all_plots(self) -> None:
        """Fetch positions and update particle/anchor coordinates without recomputing static plot limits."""
        positions = self.physics.get_positions()
        num_particles = len(positions)
        if num_particles == 0:
            return

        # 1. Update System View Particle Positions
        for i, (x, y, z) in enumerate(positions):
            if i < len(self.sys_particle_plots):
                self.sys_particle_plots[i].set_data([x], [y])

        # 2. Dynamically Find Satellite-Primary Relationship & Update Local Neighborhood View
        config = getattr(self.physics, '_current_config', [])
        primary_idx, satellite_idx, anchor_idx = 3, 4, 0

        for i, cfg in enumerate(config):
            if "primary" in cfg and cfg["primary"] is not None:
                satellite_idx = i
                primary_idx = int(cfg["primary"])
                break

        if num_particles > max(primary_idx, satellite_idx):
            px, py, _ = positions[primary_idx]
            anchor_x, anchor_y, _ = positions[anchor_idx]
            sat_x, sat_y, _ = positions[satellite_idx]

            # Update local satellite relative position
            rel_sat_x = sat_x - px
            rel_sat_y = sat_y - py
            self.local_orbit_plot.set_data([rel_sat_x], [rel_sat_y])

            # Update edge anchor direction compass pinned to the pre-calculated local boundary
            dir_x = anchor_x - px
            dir_y = anchor_y - py
            dist = np.hypot(dir_x, dir_y)

            if dist > 0:
                ux, uy = dir_x / dist, dir_y / dist
                margin_radius = self.zoom_radius * 0.97
                scale = min(abs(margin_radius / ux) if ux != 0 else float('inf'),
                            abs(margin_radius / uy) if uy != 0 else float('inf'))
                self.edge_anchor_marker.set_data([ux * scale], [uy * scale])

        self.canvas.draw_idle()

    def update_simulation_loop(self) -> None:
        """Main animation loop stepping REBOUND when running, updating timeline, and refreshing canvas."""
        if self.is_running:
            try:
                self.physics.step(multiplier=self.speed_multiplier)
                self._update_all_plots()
                self._update_timeline_display()
            except Exception as e:
                print(f"Simulation runtime warning: {e}")

        self.root.after(10, self.update_simulation_loop)


if __name__ == "__main__":
    root = tk.Tk()
    app = CelestialSimulatorUI(root)
    root.mainloop()