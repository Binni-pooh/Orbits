import tkinter as tk

from core import physics_engine
from ui.main_window import CelestialSimulatorUI


def main() -> None:
    """Application entry point for the Planetary Orbit Simulator."""
    engine = physics_engine.PhysicsEngine(time_step=1/365)

    root = tk.Tk()
    app = CelestialSimulatorUI(root, engine)
    root.mainloop()

if __name__ == "__main__":
    main()