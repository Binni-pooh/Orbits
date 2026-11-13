import rebound
import numpy as np
from typing import List, Dict, Tuple, Optional


class PhysicsEngine:
    """
    Encapsulates the REBOUND N-body simulation backend for the celestial mechanics simulator.
    Supports dynamic system construction, custom reference primaries (e.g., moons orbiting planets),
    input validation, and state resetting.
    """

    def __init__(self, time_step: float = 1/365) -> None:
        """
        Initialize the physics engine with default simulation settings and a baseline system template.

        Args:
            time_step (float): Default integration time step for the REBOUND simulation.
        """
        self.set_time_step(time_step)
        self._current_config: List[Dict[str, float]] = []
        self.load_default_system()

    def load_default_system(self) -> None:
        """
        Load the default science-fiction system configuration:
        - Particle 0: Central Star (primary anchor)
        - Particle 1: Habitable Planet (orbiting star at 1.0 AU)
        - Particle 2: Moon / Light Source (orbiting locally around Planet at 0.02 AU)
        """
        default_config = [
            {"m": 1.0, "a": 0.0, "e": 0.0, "inc": 0.0},  # Particle 0: Central Star
            {"m": 3.0e-6, "a": 1.0, "e": 0.0, "inc": 0.0},  # Particle 1: Habitable Planet
            {"m": 1.0e-7, "a": 0.003, "e": 0.01, "inc": 0.05, "primary": 1}  # Particle 2: Moon (Primary = Planet idx 1)
        ]
        self.set_custom_system(default_config)

    def set_custom_system(self, bodies_config: List[Dict[str, float]]) -> None:
        """
        Create a fresh simulation instance and construct a custom star system from validated parameters.
        Properly handles local hierarchical orbits (e.g., moons orbiting planets) using REBOUND Particle constructors.

        Args:
            bodies_config (List[Dict[str, float]]): List of body parameter dictionaries.
        """
        if not bodies_config:
            raise ValueError("System configuration cannot be empty. At least a central star must be provided.")

        # Create a fresh REBOUND simulation instance
        self.sim = rebound.Simulation()
        self.sim.units = ("AU", "Msun", "yr")
        self.sim.integrator = "ias15"  # High-precision adaptive integrator

        for index, config in enumerate(bodies_config):
            mass = config.get("m", 1.0)
            semi_major = config.get("a", 0.0)
            eccentricity = config.get("e", 0.0)
            inclination = config.get("inc", 0.0)
            primary_idx = config.get("primary", None)

            # Validate parameters before adding to REBOUND
            self._validate_body_params(mass, semi_major, eccentricity, inclination)

            # Index 0 represents the central anchor star
            if index == 0:
                self.sim.add(m=mass)
            else:
                if semi_major == 0.0:
                    raise ValueError(f"Body at index {index} is not the primary star but has semi-major axis = 0.0.")

                # If a primary index is specified, construct a local orbit relative to that body
                if primary_idx is not None:
                    if not (0 <= int(primary_idx) < len(self.sim.particles)):
                        raise ValueError(f"Invalid primary index {primary_idx} specified for body {index}.")

                    primary_particle = self.sim.particles[int(primary_idx)]

                    # Instantiate local orbiting particle using REBOUND's Particle constructor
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
                    # Default sequential adding (Jacobi coordinates relative to system center of mass so far)
                    self.sim.add(m=mass, a=semi_major, e=eccentricity, inc=inclination)

        self._current_config = bodies_config
        self.sim.move_to_com()

    def add_body(self, mass: float, semi_major_axis: float, eccentricity: float = 0.0, inclination: float = 0.0,
                 primary_index: Optional[int] = None) -> None:
        """
        Dynamically add a new celestial body to the running simulation with validation and optional primary reference.

        Args:
            mass (float): Mass of the body in solar masses (Msun).
            semi_major_axis (float): Semi-major axis in Astronomical Units (AU).
            eccentricity (float): Orbital eccentricity.
            inclination (float): Orbital inclination in radians.
            primary_index (Optional[int]): Index of the body this object orbits around (e.g., 1 for planet).
        """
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
            "m": mass,
            "a": semi_major_axis,
            "e": eccentricity,
            "inc": inclination,
            "primary": primary_index
        })

    def step(self, multiplier: float = 1.0) -> None:
        """
        Advance the N-body simulation forward by one time step scaled by a speed multiplier.

        Args:
            multiplier (float): Speed multiplier applied to the baseline time step.
        """
        if multiplier < 0:
            raise ValueError("Speed multiplier cannot be negative.")
        current_dt = self.dt * multiplier
        self.sim.integrate(self.sim.t + current_dt)

    def get_positions(self) -> List[Tuple[float, float, float]]:
        """
        Retrieve current 3D Cartesian coordinates (x, y, z) for all bodies in the system.

        Returns:
            List[Tuple[float, float, float]]: A list containing (x, y, z) tuples for each particle.
        """
        return [(particle.x, particle.y, particle.z) for particle in self.sim.particles]

    def get_orbital_elements(self) -> List[Dict[str, float]]:
        """
        Calculate and return Keplerian orbital elements for non-primary bodies relative to the star.

        Returns:
            List[Dict[str, float]]: List of orbital parameters for physics monitoring.
        """
        particles = self.sim.particles
        elements = []
        primary = particles[0]

        for i in range(1, len(particles)):
            orbit = particles[i].calculate_orbit(primary=primary)
            elements.append({
                "body_index": i,
                "semi_major_axis": orbit.a,
                "eccentricity": orbit.e,
                "inclination": orbit.inc,
                "period": orbit.P
            })

        return elements

    def reset(self) -> None:
        """Reset the simulation back to t = 0 using the active custom system configuration."""
        self.set_custom_system(self._current_config)
        self.sim.t = 0.0

    def set_time_step(self, new_dt: float) -> None:
        """
        Update the base integration time step.

        Args:
            new_dt (float): The new base time step value.
        """
        if new_dt <= 0:
            raise ValueError("Time step must be strictly greater than zero.")
        self.dt = new_dt

    def _validate_body_params(self, mass: float, semi_major_axis: float, eccentricity: float,
                              inclination: float) -> None:
        """
        Validate physical parameters to prevent unphysical values or simulation crashes.

        Raises:
            ValueError: If mass is non-positive, semi-major axis is negative, or eccentricity is invalid.
        """
        if mass <= 0:
            raise ValueError(f"Invalid mass ({mass}): Celestial body mass must be strictly greater than zero.")
        if semi_major_axis < 0:
            raise ValueError(f"Invalid semi-major axis ({semi_major_axis}): Orbital radius cannot be negative.")
        if not (0.0 <= eccentricity < 1.0):
            raise ValueError(f"Invalid eccentricity ({eccentricity}): Must be within the range [0.0, 1.0).")
        if not (-np.pi <= inclination <= np.pi):
            raise ValueError(f"Invalid inclination ({inclination}): Must be between -π and π radians.")