from typing import Iterable, List, Optional, Tuple, Union
import rebound

from core.body_config import BodyConfig, validate_system_config


class PhysicsEngine:
    """
    Encapsulates the REBOUND N-body simulation backend for the celestial mechanics simulator.
    Uses validated BodyConfig instances for dynamic system construction, hierarchical primaries,
    naming, and state resetting. Base time step defaults to 1/365 year (1 day).
    """

    def __init__(self, time_step: float = 1.0 / 365.0, nasa_system: bool = True) -> None:
        """Initialize the physics engine with a default time step and baseline solar system."""
        self.set_time_step(time_step)
        self._current_config: List[BodyConfig] = []
        self._body_names: List[str] = []
        if nasa_system:
            self.load_solar_system()
        else:
            self.load_default_system()

    def load_default_system(self) -> None:
        """Load the default Solar System configuration with separate Earth and Moon bodies."""
        default_bodies: List[BodyConfig] = [
            BodyConfig(name="Sun", m=1.0, a=0.0, e=0.0, inc=0.0, primary=None),
            BodyConfig(name="Mercury", m=1.66e-7, a=0.387, e=0.205, inc=0.063, primary=None),
            BodyConfig(name="Venus", m=2.45e-6, a=0.723, e=0.007, inc=0.059, primary=None),
            BodyConfig(name="Earth", m=3.00e-6, a=1.000, e=0.0167, inc=0.000, primary=None),
            BodyConfig(name="Moon", m=3.69e-8, a=0.00257, e=0.055, inc=0.089, primary=3),
            BodyConfig(name="Mars", m=3.23e-7, a=1.524, e=0.093, inc=0.032, primary=None),
            BodyConfig(name="Phobos", m=5.341e-15, a=6.2689e-05, e=0.015185, inc=0.44776, primary=5),
            BodyConfig(name="Deimos", m=7.245e-16, a=0.00015682, e=0.00035065, inc=0.42078, primary=5),
        ]
        self.set_custom_system(default_bodies)

    def load_solar_system(self):
        """Load the real solar system from NASA database"""
        try:
            sim = rebound.Simulation()
            sim.units = ("AU", "Msun", "yr")
            sim.integrator = "ias15"
            # NAIF IDs: 10 = Sun, 399 = Earth, 301 = Moon, 499 = Mars, 401 = Phobos, 402 = Deimos
            horizons_targets = ["Sun", "Mercury", "Venus", "399", "301", "499", "401", "402"]
            sim.add(horizons_targets)
            sim.move_to_com()
            sim.t = 0.0
            self.sim = sim
            self._body_names = ["Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Phobos", "Deimos"]
            self._current_config = []
        except Exception:
            self.load_default_system()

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
                sim.add(name=cfg.name, m=cfg.m)
            elif cfg.primary is not None:
                primary_particle = sim.particles[cfg.primary]
                dependent_body = rebound.Particle(
                    simulation=sim,
                    name=cfg.name,
                    primary=primary_particle,
                    m=cfg.m,
                    a=cfg.a,
                    e=cfg.e,
                    inc=cfg.inc,
                )
                sim.add(dependent_body)
            else:
                sim.add(name=cfg.name, m=cfg.m, a=cfg.a, e=cfg.e, inc=cfg.inc)

        sim.move_to_com()
        sim.t = 0.0

        self.sim = sim
        self._current_config = normalized_config
        self._body_names = [cfg.name for cfg in normalized_config]

    def step(self, multiplier: float = 1.0) -> None:
        """Advance the N-body simulation forward by one time step scaled by a multiplier."""
        if not multiplier > 0:
            raise ValueError("Speed multiplier cannot be negative.")
        current_dt = self.dt * multiplier
        self.sim.integrate(self.sim.t + current_dt)

    def get_positions(self) -> List[Tuple[float, float, float]]:
        """Retrieve current 3D Cartesian coordinates (x, y, z) for all bodies."""
        return [(particle.x, particle.y, particle.z) for particle in self.sim.particles]

    def get_body_names(self) -> List[str]:
        """Return display names for all particles currently in the simulation."""
        count = len(self.sim.particles)
        names: List[str] = []
        for idx in range(count):
            if idx < len(self._body_names) and self._body_names[idx]:
                names.append(self._body_names[idx])
            else:
                names.append(f"Body {idx}")
        return names

    def infer_primaries(self, max_semi_major_axis: float = 0.05) -> List[Optional[int]]:
        """Infer satellite primary indices using REBOUND relative orbits against non-Sun bodies."""
        particles = self.sim.particles
        num_particles = len(particles)
        inferred: List[Optional[int]] = [None for _ in range(num_particles)]

        for idx in range(1, num_particles):
            particle = particles[idx]
            best_primary: Optional[int] = None
            best_a = max_semi_major_axis

            # Inspect preceding non-Sun bodies so moons bind to their host planet.
            for cand_idx in range(idx - 1, 0, -1):
                if inferred[cand_idx] is not None:
                    continue
                try:
                    orb = particle.orbit(primary=particles[cand_idx])
                    if orb.a > 0.0 and 0.0 <= orb.e < 1.0 and orb.a < best_a:
                        best_a = float(orb.a)
                        best_primary = cand_idx
                except Exception:
                    continue

            inferred[idx] = best_primary

        return inferred

    def get_orbital_elements(
        self, primaries: Optional[List[Optional[int]]] = None
    ) -> List[Tuple[float, float, float, float]]:
        """Return (mass, a, e, inc) tuples using REBOUND relative orbits and inferred primaries."""
        particles = self.sim.particles
        num_particles = len(particles)
        resolved_primaries = (
            list(primaries) if primaries is not None else self.infer_primaries()
        )
        elements: List[Tuple[float, float, float, float]] = []

        for idx in range(num_particles):
            particle = particles[idx]
            mass = float(particle.m)

            if idx == 0:
                elements.append((mass, 0.0, 0.0, 0.0))
                continue

            raw_pri = resolved_primaries[idx] if idx < len(resolved_primaries) else None
            primary_idx = raw_pri if raw_pri is not None and 0 <= raw_pri < num_particles else 0

            try:
                orb = particle.orbit(primary=particles[primary_idx])
                a = float(orb.a) if orb.a > 0.0 else 0.0
                e = float(orb.e) if 0.0 <= orb.e < 1.0 else 0.0
                inc = float(orb.inc)
            except Exception:
                a, e, inc = 0.0, 0.0, 0.0

            elements.append((mass, a, e, inc))

        return elements

    def get_sim_time(self) -> float:
        """Return current simulation time in years."""
        return float(self.sim.t)

    def reset(self) -> None:
        """Reset simulation time to 0 and rebuild particles from the active BodyConfig list."""
        if self._current_config:
            self.set_custom_system(self._current_config)
        else:
            self.load_default_system()

    def set_time_step(self, new_dt: float) -> None:
        """Update the base integration time step in years."""
        if not new_dt > 0:
            raise ValueError("Time step must be strictly greater than zero.")
        self.dt = new_dt