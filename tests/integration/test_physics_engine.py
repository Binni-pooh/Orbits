import math

import pytest

from core.body_config import BodyConfig
from core.physics_engine import PhysicsEngine


EARTH_E = 0.1
@pytest.fixture
def sun_earth_config():
    return [
        BodyConfig(name="Sun", m=1.0, a=0.0, e=0.0, inc=0.0, primary=None),
        BodyConfig(name="Earth", m=3.0e-6, a=1.0, e=EARTH_E, inc=0.2, primary=None),
    ]


@pytest.fixture
def sun_earth_moon_config(sun_earth_config):
    moon = BodyConfig(name="Moon", m=3.69e-8, a=0.00257, e=0.055, inc=0.089, primary=1)
    return [*sun_earth_config, moon]


@pytest.fixture
def engine():
    """Engine with the offline default system (never hits the NASA API)."""
    return PhysicsEngine(nasa_system=False)


def flatten(positions):
    return [coord for position in positions for coord in position]


def test_set_custom_system_builds_rebound_state(engine, sun_earth_config):
    """I01: Sun + Earth -> N=2, ordered names, t=0, ias15."""
    # Act
    engine.set_custom_system(sun_earth_config)

    # Assert
    sim = engine.sim
    assert len(sim.particles) == len(sun_earth_config)
    assert sim.t == 0.0
    assert sim.integrator == "ias15"
    assert [p.name for p in sim.particles] == ["Sun", "Earth"]
    assert [p.m for p in sim.particles] == pytest.approx([1.0, 3.0e-6])
    assert sim.particles["Earth"].a == pytest.approx(1.0)
    assert sim.particles["Earth"].e == pytest.approx(EARTH_E)
    assert sim.particles["Earth"].inc == pytest.approx(0.2)


def test_get_orbital_elements(engine, sun_earth_config):
    # Arrange
    engine.set_custom_system(sun_earth_config)

    # Act
    sun, earth = engine.get_orbital_elements()

    # Assert
    assert sun == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert earth == pytest.approx((3.0e-6, 1.0, 0.1, 0.2))


def test_get_positions(engine, sun_earth_config):
    # Arrange
    engine.set_custom_system(sun_earth_config)

    # Act
    positions = engine.get_positions()

    # Assert
    sun, earth = positions
    assert len(positions) == 2
    assert all(len(p) == 3 for p in positions)
    assert all(math.isfinite(c) for c in flatten(positions))
    # REBOUND places a body at pericenter by default: r = a * (1 - e)
    assert math.dist(sun, earth) == pytest.approx(1.0 * (1 - EARTH_E), rel=1e-6)
    # center of mass at the origin
    masses = [1.0, 3.0e-6]
    com = [sum(m * p[i] for m, p in zip(masses, positions)) / sum(masses) for i in range(3)]
    assert com == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


class TestStep:
    @pytest.mark.parametrize("multiplier", [0.5, 1.0, 2.5])
    def test_advances_time_by_dt_times_multiplier(self, engine, multiplier):
        # Act
        engine.step(multiplier)

        # Assert
        assert engine.get_sim_time() == pytest.approx(engine.dt * multiplier)

    def test_moves_bodies(self, engine):
        # Arrange
        before = engine.get_positions()

        # Act
        engine.step()

        # Assert
        assert flatten(engine.get_positions()) != pytest.approx(flatten(before))


def test_moon_elements_are_relative_to_earth(engine, sun_earth_moon_config):
    # Arrange
    engine.set_custom_system(sun_earth_moon_config)

    # Act
    elements = engine.get_orbital_elements(primaries=[None, None, 1])

    # Assert
    _, earth_a, earth_e, earth_inc = elements[1]
    assert elements[2] == pytest.approx((3.69e-8, 0.00257, 0.055, 0.089))
    assert (earth_a, earth_e, earth_inc) == pytest.approx((1.0, EARTH_E, 0.2))


def test_infer_primaries_assigns_moon_to_earth(engine, sun_earth_moon_config):
    # Arrange
    engine.set_custom_system(sun_earth_moon_config)

    # Act
    primaries = engine.infer_primaries()

    # Assert
    assert primaries == [None, None, 1]


def test_restores_time_and_positions(engine, sun_earth_config):
    # Arrange
    engine.set_custom_system(sun_earth_config)
    initial_positions = engine.get_positions()
    engine.step(5)

    # Act
    engine.reset()

    # Assert
    assert engine.get_sim_time() == 0.0
    assert engine.get_body_names() == ["Sun", "Earth"]
    assert flatten(engine.get_positions()) == pytest.approx(flatten(initial_positions))


def test_holds_old_system(engine, sun_earth_config):
    # Arrange
    engine.set_custom_system(sun_earth_config)
    engine.step(5)
    sim_before = engine.sim
    time_before = engine.get_sim_time()
    positions_before = engine.get_positions()
    invalid_config = [
        {"name": "Sun", "m": 1.0},
        {"name": "Earth", "m": 3.0e-6, "a": 1.0, "e": 1},
    ]

    # Act
    with pytest.raises(ValueError, match="eccentricity must be in"):
        engine.set_custom_system(invalid_config)

    # Assert
    assert engine.sim is sim_before
    assert engine.get_sim_time() == time_before
    assert engine.get_body_names() == ["Sun", "Earth"]
    assert engine.get_positions() == positions_before
