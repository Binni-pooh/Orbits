import rebound
from typing import Iterable, List, Optional, Tuple, Union
from core.body_config import BodyConfig, validate_system_config


class PhysicsEngine:
    """
    Encapsulates the REBOUND N-body simulation backend for the celestial mechanics simulator.
    Uses validated BodyConfig instances for dynamic system construction, hierarchical primaries,
    naming, and state resetting. Base time step defaults to 1/365 year (1 day).
    """

    def __init__(self, time_step: float = 1.0 / 365.0) -> None:
        """Initialize the physics engine with a default time step and baseline solar system."""
        self.set_time_step(time_step)
        self._current_config: List[BodyConfig] = []
        self.load_default_system()

    def load_default_system(self) -> None:
        """Load the default Solar System configuration with hierarchical moon attachment."""
        default_bodies: List[BodyConfig] = [
            BodyConfig(name="Sun", m=1.0, a=0.0, e=0.0, inc=0.0, primary=None),
            BodyConfig(name="Mercury", m=1.66e-7, a=0.387, e=0.205, inc=0.063, primary=None),
            BodyConfig(name="Venus", m=2.45e-6, a=0.723, e=0.007, inc=0.059, primary=None),
            BodyConfig(name="Earth", m=3.00e-6, a=1.000, e=0.0167, inc=0.000, primary=None),
            BodyConfig(name="Moon", m=3.69e-8, a=0.00257, e=0.055, inc=0.089, primary=3),
            BodyConfig(name="Mars", m=3.23e-7, a=1.524, e=0.093, inc=0.032, primary=None),
            BodyConfig(name="Jupiter", m=9.54e-4, a=5.204, e=0.048, inc=0.022, primary=None),
            BodyConfig(name="Saturn", m=2.85e-4, a=9.582, e=0.056, inc=0.043, primary=None),
        ]
        self.set_custom_system(default_bodies)

    def set_custom_system(
        self,
        bodies_config: Iterable[Union[BodyConfig, dict]],
        default_colors: Optional[List[str]] = None,
    ) -> None:
        """Validate bodies into BodyConfig objects and rebuild the REBOUND simulation."""
        normalized_config: List[BodyConfig] = validate_system_config(
            bodies_config, default_colors=default_colors
        )

        sim = rebound.Simulation()
        sim.units = ("AU", "Msun", "yr")
        sim.integrator = "ias15"

        for index, cfg in enumerate(normalized_config):
            if index == 0:
                sim.add(m=cfg.m)
            elif cfg.primary is not None:
                primary_particle = sim.particles[cfg.primary]
                dependent_body = rebound.Particle(
                    simulation=sim,
                    primary=primary_particle,
                    m=cfg.m,
                    a=cfg.a,
                    e=cfg.e,
                    inc=cfg.inc,
                )
                sim.add(dependent_body)
            else:
                sim.add(m=cfg.m, a=cfg.a, e=cfg.e, inc=cfg.inc)

        sim.move_to_com()
        sim.t = 0.0

        self.sim = sim
        self._current_config = normalized_config

    def step(self, multiplier: float = 1.0) -> None:
        """Advance the N-body simulation forward by one time step scaled by a multiplier."""
        if multiplier < 0:
            raise ValueError("Speed multiplier cannot be negative.")
        current_dt = self.dt * multiplier
        self.sim.integrate(self.sim.t + current_dt)

    def get_positions(self) -> List[Tuple[float, float, float]]:
        """Retrieve current 3D Cartesian coordinates (x, y, z) for all bodies."""
        return [(particle.x, particle.y, particle.z) for particle in self.sim.particles]

    def reset(self) -> None:
        """Reset simulation time to 0 and rebuild particles from the active BodyConfig list."""
        self.set_custom_system(self._current_config)

    def set_time_step(self, new_dt: float) -> None:
        """Update the base integration time step in years."""
        if new_dt <= 0:
            raise ValueError("Time step must be strictly greater than zero.")
        self.dt = new_dt