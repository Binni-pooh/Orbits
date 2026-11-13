import tkinter as tk

import rebound
from matplotlib import pyplot as plt

from core import physics_engine
from ui.main_window import CelestialSimulatorUI

def main() -> None:
    """Application entry point for the Planetary Orbit Simulator."""
    engine = physics_engine.PhysicsEngine(time_step=0.01)
    engine.step(70)
    # Generate the REBOUND orbit plot
    fig = rebound.OrbitPlot(engine.sim)

    # Display the plot window and block script termination until closed by the user
    plt.show()
    # root = tk.Tk()
    # app = CelestialSimulatorUI(root)
    # root.mainloop()

if __name__ == "__main__":
    main()