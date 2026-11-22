import tkinter as tk
from tkinter import ttk, messagebox, colorchooser
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core.body_config import BodyConfig, validate_system_config
from core.physics_engine import PhysicsEngine


class CelestialSimulatorUI:
    """
    Tkinter-based graphical user interface for an adaptable celestial mechanics simulator.
    Features a draggable PanedWindow divider between dual orbital plots on the left and
    stacked control, timeline, and particle list panels on the right. Reads simulation
    positions and orbital elements through PhysicsEngine methods while owning UI visual metadata.
    """

    def __init__(self, root: tk.Tk, physics: Optional[PhysicsEngine] = None,) -> None:
        """Initialize the main window, physics backend, layout panes, and animation loop."""
        self.root = root
        self.root.title("Adaptable N-Body Celestial Mechanics Simulator")
        self.root.geometry("1440x820")
        self.root.minsize(960, 600)

        if physics is None:
            try:
                physics = PhysicsEngine(time_step=1.0 / 365.0)
            except Exception as e:
                messagebox.showerror("Initialization Error", f"Failed to initialize physics engine:\n{e}")
                self.root.destroy()
                return

        self.physics = physics

        # Simulation starts paused at launch so the user starts it manually.
        self.is_running = False
        self.speed_multiplier = 1.0
        self.zoom_radius = 1.0
        self.focused_particle_idx = 3
        self.particle_row_widgets: List[Dict[str, object]] = []

        self.body_names: List[str] = []
        self.body_primaries: List[Optional[int]] = []
        self.body_colors: List[str] = []

        self._init_ui_state_from_engine()
        self._create_main_layout()
        self._rebuild_particle_list_ui()
        self._initialize_dynamic_plots()
        self.update_simulation_loop()

    def _create_main_layout(self) -> None:
        """Build a resizable horizontal PanedWindow with plots on the left and panels on the right."""
        root_container = ttk.Frame(self.root)
        root_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12, pady=10)

        paned = ttk.PanedWindow(root_container, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left_column = ttk.Frame(paned, padding=(0, 0, 6, 0))
        right_column = ttk.Frame(paned, padding=(6, 0, 0, 0))

        # Allow both panes to shrink and expand smoothly across the draggable sash.
        paned.add(left_column, weight=3)
        paned.add(right_column, weight=2)

        self._create_dual_visualization_canvas(left_column)
        self._create_control_panel(right_column)
        self._create_timeline_panel(right_column)
        self._create_particle_editor_panel(right_column)

        # Position the sash after initial geometry settles so the right panel has room on startup.
        self.root.after(50, lambda: self._set_initial_sash_position(paned))

    def _set_initial_sash_position(self, paned: ttk.PanedWindow) -> None:
        """Set a 60/40 initial split (plots on left, stacked panels on right) while keeping the sash draggable."""
        paned.update_idletasks()
        total_width = paned.winfo_width()
        if total_width > 400:
            # Place the divider at 60% of the pane width so the left plots get 60% and right gets 40%.
            sash_x = int(total_width * 0.60)
            try:
                paned.sashpos(0, sash_x)
            except tk.TclError:
                pass

    def _create_control_panel(self, parent: ttk.Frame) -> None:
        """Create simulation control widgets with Start/Stop toggle, Reset time, and speed slider."""
        control_frame = ttk.LabelFrame(parent, text="Simulation Control Panel", padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))

        self.btn_toggle = ttk.Button(control_frame, text="Start", command=self.toggle_simulation)
        self.btn_toggle.pack(side=tk.LEFT, padx=(0, 5))

        btn_reset = ttk.Button(control_frame, text="Reset", command=self.reset_simulation)
        btn_reset.pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)

        ttk.Label(control_frame, text="Speed:").pack(side=tk.LEFT, padx=(0, 4))
        self.speed_slider = ttk.Scale(
            control_frame,
            from_=0.1,
            to=5.0,
            value=1.0,
            orient=tk.HORIZONTAL,
            command=self.update_speed,
        )
        self.speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        self.speed_label = ttk.Label(control_frame, text="1.0 day/s", width=10)
        self.speed_label.pack(side=tk.LEFT, padx=(4, 0))

    def _create_timeline_panel(self, parent: ttk.Frame) -> None:
        """Create timeline readout and annual orbital progress bar."""
        timeline_frame = ttk.LabelFrame(parent, text="Simulation Timeline & Progress", padding=10)
        timeline_frame.pack(side=tk.TOP, fill=tk.X, pady=(0, 8))

        timeline_frame.columnconfigure(1, weight=1)

        self.time_text_label = ttk.Label(
            timeline_frame,
            text="Elapsed Time: Year 1 | Day 1 (Total: 0 days)",
            font=("Segoe UI", 10, "bold"),
        )
        self.time_text_label.grid(row=0, column=0, columnspan=3, sticky=tk.W, padx=2, pady=(0, 6))

        ttk.Label(timeline_frame, text="Current Year Progress:").grid(row=1, column=0, sticky=tk.W, padx=2)

        self.year_progress_bar = ttk.Progressbar(
            timeline_frame,
            orient=tk.HORIZONTAL,
            length=180,
            mode="determinate",
            maximum=100.0,
        )
        self.year_progress_bar.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=8, pady=2)

        self.progress_pct_label = ttk.Label(timeline_frame, text="0.0%", width=6)
        self.progress_pct_label.grid(row=1, column=2, sticky=tk.E, padx=2)

    def _create_dual_visualization_canvas(self, parent: ttk.Frame) -> None:
        """Initialize side-by-side system-wide and local neighborhood Matplotlib subplots."""
        # Use a modest figsize so the embedded canvas does not block shrinking the plot pane.
        self.fig, (self.ax_system, self.ax_planet) = plt.subplots(1, 2, figsize=(8, 5))
        self.fig.patch.set_facecolor("#181825")
        self.fig.subplots_adjust(wspace=0.28, left=0.09, right=0.97, top=0.90, bottom=0.11)

        self._style_axes(self.ax_system, "System-Wide Orbital View", border_color="#454568")
        self.ax_system.set_xlabel("AU", color="white", fontsize=10)
        self.ax_system.set_ylabel("AU", color="white", fontsize=10)

        self._style_axes(self.ax_planet, "Local Neighborhood View", border_color="#454568")
        self.ax_planet.set_xlabel("AU", color="white", fontsize=10)
        self.ax_planet.set_ylabel("AU", color="white", fontsize=10)

        self.local_center_plot = None
        self.local_satellite_plots: List[Tuple[int, object]] = []
        self.edge_anchor_marker = None

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        # Override the default figsize pixel request so the plot pane can shrink freely.
        canvas_widget.configure(width=1, height=1)

    def _create_particle_editor_panel(self, parent: ttk.Frame) -> None:
        """Create a scrollable particle list with horizontal and vertical scroll support."""
        list_frame = ttk.LabelFrame(parent, text="Particles List", padding=8)
        list_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)

        canvas_container = tk.Canvas(list_frame, highlightthickness=0)
        v_scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=canvas_container.yview)
        h_scrollbar = ttk.Scrollbar(list_frame, orient=tk.HORIZONTAL, command=canvas_container.xview)
        self.particles_list_inner = ttk.Frame(canvas_container)

        self.particles_list_inner.bind(
            "<Configure>",
            lambda e: canvas_container.configure(scrollregion=canvas_container.bbox("all")),
        )

        canvas_container.create_window((0, 0), window=self.particles_list_inner, anchor="nw")
        canvas_container.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)

        canvas_container.grid(row=0, column=0, sticky=(tk.N, tk.S, tk.E, tk.W))
        v_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        h_scrollbar.grid(row=1, column=0, sticky=(tk.E, tk.W))

        self.add_particle_btn = ttk.Button(
            self.particles_list_inner, text="+ Add Particle", command=self._add_particle_row
        )

    def _default_hex_color(self, index: int, total: int) -> str:
        """Return a default hex color from Matplotlib's tab10 palette for particle index."""
        cmap = plt.get_cmap("tab10")
        rgba = cmap(index / max(1, total - 1))
        return mcolors.to_hex(rgba)

    def _default_palette_for_count(self, total: int) -> List[str]:
        """Generate fallback hex colors for a list of total particles."""
        return [self._default_hex_color(i, max(1, total)) for i in range(max(1, total))]

    def _normalize_color_hex(self, raw_color: str, fallback_idx: int = 0) -> str:
        """Normalize a color string to #rrggbb or fall back to the default palette color."""
        fallback = self._default_hex_color(fallback_idx, max(1, len(self.particle_row_widgets)))
        try:
            return BodyConfig.normalize_color(raw_color, fallback_hex=fallback)
        except ValueError:
            return fallback

    def _pick_row_color(self, row_data: Dict[str, object]) -> None:
        """Open the system color picker and sync the selected hex value to the row."""
        current_hex = self._normalize_color_hex(row_data["color"].get())
        _, picked_hex = colorchooser.askcolor(color=current_hex, title="Select Particle Color", parent=self.root)
        if picked_hex:
            row_data["color"].set(picked_hex)
            self._sync_color_swatch(row_data)

    def _sync_color_swatch(self, row_data: Dict[str, object]) -> None:
        """Update the row's color preview button background to match its hex entry."""
        swatch = row_data.get("color_btn")
        if swatch is None:
            return
        preview_hex = self._normalize_color_hex(row_data["color"].get())
        try:
            swatch.configure(bg=preview_hex, activebackground=preview_hex)
        except tk.TclError:
            pass

    def _sync_ui_metadata_from_configs(self, configs: List[BodyConfig]) -> None:
        """Store UI-only metadata (names, primaries, and hex colors) without storing config in physics."""
        defaults = self._default_palette_for_count(len(configs))
        self.body_names = [cfg.name for cfg in configs]
        self.body_primaries = [cfg.primary for cfg in configs]
        self.body_colors = [
            self._normalize_color_hex(cfg.color or defaults[idx], fallback_idx=idx)
            for idx, cfg in enumerate(configs)
        ]

    def _init_ui_state_from_engine(self) -> None:
        """Initialize UI body metadata directly from PhysicsEngine methods."""
        names = self.physics.get_body_names()
        inferred_primaries = self.physics.infer_primaries()
        count = max(len(names), len(inferred_primaries))
        defaults = self._default_palette_for_count(max(1, count))

        self.body_names = [
            names[i] if i < len(names) else f"Body {i}"
            for i in range(count)
        ]
        self.body_primaries = [
            inferred_primaries[i] if i < len(inferred_primaries) else None
            for i in range(count)
        ]
        self.body_colors = [defaults[i] for i in range(count)]

    def _snapshot_from_simulation(self) -> List[BodyConfig]:
        """Build BodyConfig rows from PhysicsEngine elements and UI-owned visual metadata."""
        elements = self.physics.get_orbital_elements(primaries=self.body_primaries)
        count = len(elements)
        defaults = self._default_palette_for_count(max(1, count))
        rows: List[BodyConfig] = []

        for idx, (mass, a, e, inc) in enumerate(elements):
            name = self.body_names[idx] if idx < len(self.body_names) else f"Body {idx}"
            primary = self.body_primaries[idx] if idx < len(self.body_primaries) else None
            color = self.body_colors[idx] if idx < len(self.body_colors) else defaults[idx]
            rows.append(
                BodyConfig(name=name, m=mass, a=a, e=e, inc=inc, primary=primary, color=color)
            )
        return rows

    def _rebuild_particle_list_ui(self) -> None:
        """Populate particle rows from PhysicsEngine orbital elements and UI display metadata."""
        for child in self.particles_list_inner.winfo_children():
            if child is not self.add_particle_btn:
                child.destroy()
        self.particle_row_widgets.clear()

        headers = ["#", "Name", "Mass (Msun)", "a (AU)", "e", "inc (rad)", "Pri", "Color", "", "View", ""]
        for col_idx, text in enumerate(headers):
            ttk.Label(self.particles_list_inner, text=text, font=("Segoe UI", 8, "bold")).grid(
                row=0, column=col_idx, padx=2, pady=(0, 4), sticky=tk.W
            )

        for idx, cfg in enumerate(self._snapshot_from_simulation()):
            self._insert_particle_row(row_num=idx + 1, cfg=cfg)

        self._position_add_button()

    def _insert_particle_row(self, row_num: int, cfg: BodyConfig) -> None:
        """Create an editable row for a single BodyConfig instance."""
        body_idx = row_num - 1
        idx_label = ttk.Label(self.particles_list_inner, text=str(body_idx), width=2)
        idx_label.grid(row=row_num, column=0, padx=2, pady=2)

        name_var = tk.StringVar(value=cfg.name)
        mass_var = tk.StringVar(value=f"{cfg.m:.3e}")
        a_var = tk.StringVar(value=f"{cfg.a:.5g}")
        e_var = tk.StringVar(value=f"{cfg.e:.5g}")
        inc_var = tk.StringVar(value=f"{cfg.inc:.5g}")
        primary_var = tk.StringVar(value="" if cfg.primary is None else str(cfg.primary))
        initial_color = self._normalize_color_hex(cfg.color or "", fallback_idx=body_idx)
        color_var = tk.StringVar(value=initial_color)

        name_entry = ttk.Entry(self.particles_list_inner, textvariable=name_var, width=9)
        mass_entry = ttk.Entry(self.particles_list_inner, textvariable=mass_var, width=9)
        a_entry = ttk.Entry(self.particles_list_inner, textvariable=a_var, width=7)
        e_entry = ttk.Entry(self.particles_list_inner, textvariable=e_var, width=6)
        inc_entry = ttk.Entry(self.particles_list_inner, textvariable=inc_var, width=6)
        primary_entry = ttk.Entry(self.particles_list_inner, textvariable=primary_var, width=3)
        color_entry = ttk.Entry(self.particles_list_inner, textvariable=color_var, width=8)

        name_entry.grid(row=row_num, column=1, padx=2, pady=2)
        mass_entry.grid(row=row_num, column=2, padx=2, pady=2)
        a_entry.grid(row=row_num, column=3, padx=2, pady=2)
        e_entry.grid(row=row_num, column=4, padx=2, pady=2)
        inc_entry.grid(row=row_num, column=5, padx=2, pady=2)
        primary_entry.grid(row=row_num, column=6, padx=2, pady=2)
        color_entry.grid(row=row_num, column=7, padx=2, pady=2)

        row_data: Dict[str, object] = {
            "idx_label": idx_label,
            "name": name_var,
            "m": mass_var,
            "a": a_var,
            "e": e_var,
            "inc": inc_var,
            "primary": primary_var,
            "color": color_var,
            "entries": [name_entry, mass_entry, a_entry, e_entry, inc_entry, primary_entry, color_entry],
            "color_btn": None,
            "view_btn": None,
            "remove_btn": None,
        }

        color_btn = tk.Button(
            self.particles_list_inner,
            text="",
            width=2,
            bg=initial_color,
            activebackground=initial_color,
            relief=tk.GROOVE,
            command=lambda r=row_data: self._pick_row_color(r),
        )
        color_btn.grid(row=row_num, column=8, padx=2, pady=2)
        row_data["color_btn"] = color_btn

        color_var.trace_add("write", lambda *_, r=row_data: self._sync_color_swatch(r))

        view_btn = ttk.Button(
            self.particles_list_inner,
            text="Focus",
            width=5,
            command=lambda r=row_data: self._focus_local_view_on_row(r),
        )
        view_btn.grid(row=row_num, column=9, padx=2, pady=2)
        row_data["view_btn"] = view_btn

        if row_num > 1:
            remove_btn = ttk.Button(
                self.particles_list_inner,
                text="X",
                width=2,
                command=lambda r=row_data: self._remove_particle_row(r),
            )
            remove_btn.grid(row=row_num, column=10, padx=2, pady=2)
            row_data["remove_btn"] = remove_btn

        self.particle_row_widgets.append(row_data)

    def _position_add_button(self) -> None:
        """Place the Add Particle button immediately after the last particle row."""
        end_row = len(self.particle_row_widgets) + 1
        self.add_particle_btn.grid(row=end_row, column=0, columnspan=11, pady=(8, 4), sticky=tk.W)

    def _add_particle_row(self) -> None:
        """Append a new BodyConfig row and keep the Add button at the end of the list."""
        next_idx = len(self.particle_row_widgets)
        default_new_body = BodyConfig(
            name=f"Body {next_idx}",
            m=3.0e-6,
            a=2.0 + 0.5 * next_idx,
            e=0.01,
            inc=0.0,
            primary=None,
            color=self._default_hex_color(next_idx, next_idx + 1),
        )
        self._insert_particle_row(row_num=next_idx + 1, cfg=default_new_body)
        self._refresh_row_indices()

    def _remove_particle_row(self, target_row: Dict[str, object]) -> None:
        """Remove a non-primary particle row and re-index remaining rows."""
        if len(self.particle_row_widgets) <= 1 or target_row not in self.particle_row_widgets:
            return

        removed_idx = self.particle_row_widgets.index(target_row)
        self.particle_row_widgets.remove(target_row)

        for widget_key in ("idx_label", "color_btn", "view_btn", "remove_btn"):
            widget = target_row.get(widget_key)
            if widget is not None:
                widget.destroy()
        for entry in target_row.get("entries", []):
            entry.destroy()

        if self.focused_particle_idx == removed_idx:
            self.focused_particle_idx = 0
        elif self.focused_particle_idx > removed_idx:
            self.focused_particle_idx -= 1

        self._refresh_row_indices()

    def _refresh_row_indices(self) -> None:
        """Re-grid particle rows sequentially and move the Add button to the end."""
        for idx, row in enumerate(self.particle_row_widgets):
            grid_row = idx + 1
            row["idx_label"].configure(text=str(idx))
            row["idx_label"].grid(row=grid_row, column=0, padx=2, pady=2)
            for col_offset, entry in enumerate(row["entries"]):
                entry.grid(row=grid_row, column=col_offset + 1, padx=2, pady=2)
            color_btn = row.get("color_btn")
            if color_btn is not None:
                color_btn.grid(row=grid_row, column=8, padx=2, pady=2)
            view_btn = row.get("view_btn")
            if view_btn is not None:
                view_btn.grid(row=grid_row, column=9, padx=2, pady=2)
            remove_btn = row.get("remove_btn")
            if remove_btn is not None:
                remove_btn.grid(row=grid_row, column=10, padx=2, pady=2)

        self._position_add_button()

    def _focus_local_view_on_row(self, target_row: Dict[str, object]) -> None:
        """Switch the local neighborhood view to center on the particle corresponding to target_row."""
        if target_row not in self.particle_row_widgets:
            return
        self.focused_particle_idx = self.particle_row_widgets.index(target_row)
        self._update_local_view_limits()
        self._rebuild_local_view_artists()
        self._update_all_plots()

    def _collect_config_from_ui(self) -> List[BodyConfig]:
        """Parse and validate all rows from the particle list into BodyConfig objects."""
        raw_rows = [
            {
                "name": row["name"].get(),
                "m": row["m"].get(),
                "a": row["a"].get(),
                "e": row["e"].get(),
                "inc": row["inc"].get(),
                "primary": row["primary"].get(),
                "color": row["color"].get(),
            }
            for row in self.particle_row_widgets
        ]
        defaults = self._default_palette_for_count(len(raw_rows))
        validated = validate_system_config(raw_rows, default_colors=defaults)

        for row, cfg in zip(self.particle_row_widgets, validated):
            if cfg.color:
                row["color"].set(cfg.color)
            self._sync_color_swatch(row)

        return validated

    def _calculate_marker_size(self, mass: float) -> float:
        """Calculate marker size from mass: 14.0 + 1.5 * log10(mass)."""
        if mass <= 0:
            return 2.0
        return max(2.0, 14.0 + 1.5 * np.log10(mass))

    def _update_local_view_limits(self) -> None:
        """Compute local view limits from PhysicsEngine orbital elements using a * (1 + e) + 10%."""
        elements = self.physics.get_orbital_elements(primaries=self.body_primaries)
        num_particles = len(elements)
        if num_particles == 0:
            self.zoom_radius = 1.10
            self.ax_planet.set_xlim(-1.10, 1.10)
            self.ax_planet.set_ylim(-1.10, 1.10)
            return

        if self.focused_particle_idx >= num_particles:
            self.focused_particle_idx = 0

        focused_name = (
            self.body_names[self.focused_particle_idx]
            if self.focused_particle_idx < len(self.body_names)
            else f"Body {self.focused_particle_idx}"
        )
        self.ax_planet.set_title(f"Local View: {focused_name}", color="white", fontsize=11, pad=10)

        satellite_apapses: List[float] = []
        for idx, (_, sat_a, sat_e, _) in enumerate(elements):
            pri = self.body_primaries[idx] if idx < len(self.body_primaries) else None
            if pri is not None and pri == self.focused_particle_idx:
                satellite_apapses.append(sat_a * (1.0 + sat_e))

        if satellite_apapses:
            local_limit = max(satellite_apapses) * 1.10
        else:
            _, own_a, own_e, _ = elements[self.focused_particle_idx]
            local_limit = (own_a * (1.0 + own_e)) * 1.10 if own_a > 0 else 1.10

        self.zoom_radius = local_limit
        self.ax_planet.set_xlim(-local_limit, local_limit)
        self.ax_planet.set_ylim(-local_limit, local_limit)

    def _rebuild_local_view_artists(self) -> None:
        """Rebuild local view artists and legend from PhysicsEngine orbital elements and UI metadata."""
        while self.ax_planet.lines:
            self.ax_planet.lines[0].remove()

        self.local_satellite_plots.clear()
        elements = self.physics.get_orbital_elements(primaries=self.body_primaries)
        num_particles = len(elements)
        if num_particles == 0:
            self.edge_anchor_marker = None
            return

        center_idx = self.focused_particle_idx if self.focused_particle_idx < num_particles else 0
        defaults = self._default_palette_for_count(num_particles)

        center_mass, _, _, _ = elements[center_idx]
        center_color = self.body_colors[center_idx] if center_idx < len(self.body_colors) else defaults[center_idx]
        center_label = self.body_names[center_idx] if center_idx < len(self.body_names) else f"Body {center_idx}"

        self.local_center_plot, = self.ax_planet.plot(
            [0],
            [0],
            marker="o",
            markersize=self._calculate_marker_size(center_mass),
            color=center_color,
            linestyle="None",
            label=center_label,
        )

        for sat_idx, (sat_mass, _, _, _) in enumerate(elements):
            pri = self.body_primaries[sat_idx] if sat_idx < len(self.body_primaries) else None
            if pri is not None and pri == center_idx and sat_idx != center_idx:
                sat_color = self.body_colors[sat_idx] if sat_idx < len(self.body_colors) else defaults[sat_idx]
                sat_label = self.body_names[sat_idx] if sat_idx < len(self.body_names) else f"Body {sat_idx}"
                sat_line, = self.ax_planet.plot(
                    [],
                    [],
                    marker="o",
                    markersize=self._calculate_marker_size(sat_mass),
                    color=sat_color,
                    linestyle="None",
                    label=sat_label,
                )
                self.local_satellite_plots.append((sat_idx, sat_line))

        if center_idx != 0:
            anchor_color = self.body_colors[0] if self.body_colors else defaults[0]
            anchor_label = self.body_names[0] if self.body_names else "Anchor"
            self.edge_anchor_marker, = self.ax_planet.plot(
                [],
                [],
                marker="*",
                markersize=10,
                color=anchor_color,
                linestyle="None",
                label=f"{anchor_label} Direction",
            )
        else:
            self.edge_anchor_marker = None

        self.ax_planet.legend(
            loc="upper right", facecolor="#22223b", edgecolor="#454568", labelcolor="white", fontsize=8
        )

    def _initialize_dynamic_plots(self) -> None:
        """Create system plot artists and compute apapsis limits using PhysicsEngine orbital elements."""
        while self.ax_system.lines:
            self.ax_system.lines[0].remove()

        self.sys_particle_plots = []
        elements = self.physics.get_orbital_elements(primaries=self.body_primaries)
        num_particles = len(elements)
        defaults = self._default_palette_for_count(max(1, num_particles))

        for i, (mass, _, _, _) in enumerate(elements):
            color = self.body_colors[i] if i < len(self.body_colors) else defaults[i]
            label = self.body_names[i] if i < len(self.body_names) else f"Body {i}"

            line, = self.ax_system.plot(
                [], [], marker="o", markersize=self._calculate_marker_size(mass), color=color, linestyle="None", label=label
            )
            self.sys_particle_plots.append(line)

        self.ax_system.legend(
            loc="upper right", facecolor="#22223b", edgecolor="#454568", labelcolor="white", fontsize=7, ncol=2
        )

        apapses: List[float] = []
        for i, (_, a, e, _) in enumerate(elements):
            own_apapsis = a * (1.0 + e)
            pri = self.body_primaries[i] if i < len(self.body_primaries) else None
            if i == 0 or pri is None or pri == 0 or pri >= num_particles:
                apapses.append(own_apapsis)
            else:
                _, pri_a, pri_e, _ = elements[pri]
                apapses.append((pri_a * (1.0 + pri_e)) + own_apapsis)

        max_sys_apapsis = max(apapses) if apapses else 1.0
        sys_limit = max_sys_apapsis * 1.10
        self.ax_system.set_xlim(-sys_limit, sys_limit)
        self.ax_system.set_ylim(-sys_limit, sys_limit)

        self._update_local_view_limits()
        self._rebuild_local_view_artists()
        self._update_all_plots()

    def _style_axes(self, ax: plt.Axes, title: str, border_color: str) -> None:
        """Apply dark theme styling and thin grid lines to an Axes object."""
        ax.set_aspect("equal")
        ax.set_facecolor("#0d0d1a")
        ax.tick_params(colors="white", labelcolor="white", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
        ax.set_title(title, color="white", fontsize=11, pad=10)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.3, color="#555577")

    def toggle_simulation(self) -> None:
        """Toggle between Start and Stop states."""
        self.is_running = not self.is_running
        self.btn_toggle.config(text="Stop" if self.is_running else "Start")
        self._update_timeline_display()

    def reset_simulation(self) -> None:
        """Send UI rows to PhysicsEngine, sync UI metadata, reset time to 0, and redraw plots."""
        try:
            updated_config: List[BodyConfig] = self._collect_config_from_ui()
            self._sync_ui_metadata_from_configs(updated_config)
            self.physics.set_custom_system(updated_config)
            self.speed_slider.set(1.0)
            self.speed_multiplier = 1.0
            self.speed_label.config(text="1.0 day/s")
            self.is_running = False
            self.btn_toggle.config(text="Start")
            self._rebuild_particle_list_ui()
            self._initialize_dynamic_plots()
            self._update_timeline_display()
            self.canvas.draw()
        except Exception as e:
            messagebox.showerror("Reset Error", f"Failed to reset simulation:\n{e}")

    def update_speed(self, val: str) -> None:
        """Update speed multiplier and day/s label from slider."""
        self.speed_multiplier = float(val)
        self.speed_label.config(text=f"{self.speed_multiplier:.1f} day/s")

    def _update_timeline_display(self) -> None:
        """Update elapsed time label and annual progress bar using PhysicsEngine simulation time."""
        sim_time_years = self.physics.get_sim_time()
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
        """Update particle positions in system view and local neighborhood view."""
        positions = self.physics.get_positions()
        num_particles = len(positions)
        if num_particles == 0:
            return

        for i, (x, y, _) in enumerate(positions):
            if i < len(self.sys_particle_plots):
                self.sys_particle_plots[i].set_data([x], [y])

        center_idx = self.focused_particle_idx if self.focused_particle_idx < num_particles else 0
        anchor_idx = 0

        cx, cy, _ = positions[center_idx]
        ax, ay, _ = positions[anchor_idx]

        for sat_idx, sat_line in self.local_satellite_plots:
            if sat_idx < num_particles:
                sx, sy, _ = positions[sat_idx]
                sat_line.set_data([sx - cx], [sy - cy])

        if self.edge_anchor_marker is not None:
            dir_x = ax - cx
            dir_y = ay - cy
            dist = np.hypot(dir_x, dir_y)

            if dist > 0:
                ux, uy = dir_x / dist, dir_y / dist
                margin_radius = self.zoom_radius * 0.97
                scale = min(
                    abs(margin_radius / ux) if ux != 0 else float("inf"),
                    abs(margin_radius / uy) if uy != 0 else float("inf"),
                )
                self.edge_anchor_marker.set_data([ux * scale], [uy * scale])
            else:
                self.edge_anchor_marker.set_data([], [])

        self.canvas.draw_idle()

    def update_simulation_loop(self) -> None:
        """Advance simulation and refresh UI every 10ms when running."""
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