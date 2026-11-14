import rebound
import numpy as np
from typing import List, Dict, Tuple, Optional


class PhysicsEngine:
    """
    Encapsulates the REBOUND N-body simulation backend for the celestial mechanics simulator.
    Supports dynamic system construction, custom reference primaries (e.g., moons orbiting planets),
    input validation, and state resetting. Base time step defaults to 1/365 year (1 day).
    """

    def __init__(self, time_step: float = 1.0 / 365.0) -> None:
        self.set_time_step(time_step)
        self._current_config: List[Dict[str, float]] = []
        self.load_default_system()

    def load_default_system(self) -> None:
        """
        Load the default Solar System configuration with hierarchical moon attachment:
        - Particle 0: Sun (primary anchor)
        - Particle 1: Mercury
        - Particle 2: Venus
        - Particle 3: Earth
        - Particle 4: Moon (orbiting locally around Earth at index 3)
        - Particle 5: Mars
        - Particle 6: Jupiter
        - Particle 7: Saturn
        """
        default_config = [
            {"m": 1.0, "a": 0.0, "e": 0.0, "inc": 0.0},  # Particle 0: Sun
            {"m": 1.66e-7, "a": 0.387, "e": 0.205, "inc": 0.063},  # Particle 1: Mercury
            {"m": 2.45e-6, "a": 0.723, "e": 0.007, "inc": 0.059},  # Particle 2: Venus
            {"m": 3.00e-6, "a": 1.000, "e": 0.0167, "inc": 0.000},  # Particle 3: Earth
            {"m": 3.69e-8, "a": 0.00257, "e": 0.055, "inc": 0.089, "primary": 3},
            # Particle 4: Moon (Primary = Earth idx 3)
            {"m": 3.23e-7, "a": 1.524, "e": 0.093, "inc": 0.032},  # Particle 5: Mars
            {"m": 9.54e-4, "a": 5.204, "e": 0.048, "inc": 0.022},  # Particle 6: Jupiter
            {"m": 2.85e-4, "a": 9.582, "e": 0.056, "inc": 0.043}  # Particle 7: Saturn
        ]
        self.set_custom_system(default_config)

    def _validate_body_params(self, mass: float, semi_major_axis: float, eccentricity: float,
                              inclination: float) -> None:
        if mass <= 0:
            raise ValueError(f"Invalid mass ({mass}): Celestial body mass must be strictly greater than zero.")
        if semi_major_axis < 0:
            raise ValueError(f"Invalid semi-major axis ({semi_major_axis}): Orbital radius cannot be negative.")
        if not (0.0 <= eccentricity < 1.0):
            raise ValueError(f"Invalid eccentricity ({eccentricity}): Must be within the range [0.0, 1.0).")
        if not (-np.pi <= inclination <= np.pi):
            raise ValueError(f"Invalid inclination ({inclination}): Must be between -π and π radians.")

    def set_custom_system(self, bodies_config: List[Dict[str, float]]) -> None:
        """Create a fresh simulation instance and construct a custom star system from validated parameters."""
        if not bodies_config:
            raise ValueError("System configuration cannot be empty. At least a central star must be provided.")

        self.sim = rebound.Simulation()
        self.sim.units = ("AU", "Msun", "yr")
        self.sim.integrator = "ias15"

        for index, config in enumerate(bodies_config):
            mass = config.get("m", 1.0)
            semi_major = config.get("a", 0.0)
            eccentricity = config.get("e", 0.0)
            inclination = config.get("inc", 0.0)
            primary_idx = config.get("primary", None)

            self._validate_body_params(mass, semi_major, eccentricity, inclination)

            if index == 0:
                self.sim.add(m=mass)
            else:
                if semi_major == 0.0:
                    raise ValueError(f"Body at index {index} is not the primary star but has semi-major axis = 0.0.")

                if primary_idx is not None:
                    if not (0 <= int(primary_idx) < len(self.sim.particles)):
                        raise ValueError(f"Invalid primary index {primary_idx} specified for body {index}.")

                    primary_particle = self.sim.particles[int(primary_idx)]
                    dependent_body = rebound.Particle(
                        simulation=self.sim,
                        primary=primary_particle,
                        m=mass,
                        a=semi_major,
                        e=eccentricity,
                        inc=inclination
                    )
                    self.sim.add(dependent_body)
                else:
                    self.sim.add(m=mass, a=semi_major, e=eccentricity, inc=inclination)

        self._current_config = bodies_config
        self.sim.move_to_com()

    def add_body(self, mass: float, semi_major_axis: float, eccentricity: float = 0.0, inclination: float = 0.0,
                 primary_index: Optional[int] = None) -> None:
        self._validate_body_params(mass, semi_major_axis, eccentricity, inclination)
        if primary_index is not None:
            if not (0 <= primary_index < len(self.sim.particles)):
                raise ValueError(f"Invalid primary index {primary_index}.")
            primary_particle = self.sim.particles[primary_index]
            self.sim.add(m=mass, a=semi_major_axis, e=eccentricity, inc=inclination, primary=primary_particle)
        else:
            self.sim.add(m=mass, a=semi_major_axis, e=eccentricity, inc=inclination)

        self.sim.move_to_com()
        self._current_config.append({
            "m": mass, "a": semi_major_axis, "e": eccentricity, "inc": inclination, "primary": primary_index
        })

    def step(self, multiplier: float = 1.0) -> None:
        if multiplier < 0:
            raise ValueError("Speed multiplier cannot be negative.")
        current_dt = self.dt * multiplier
        self.sim.integrate(self.sim.t + current_dt)

    def get_positions(self) -> List[Tuple[float, float, float]]:
        return [(particle.x, particle.y, particle.z) for particle in self.sim.particles]

    def reset(self) -> None:
        self.set_custom_system(self._current_config)
        self.sim.t = 0.0

    def set_time_step(self, new_dt: float) -> None:
        if new_dt <= 0:
            raise ValueError("Time step must be strictly greater than zero.")
        self.dt = new_dt