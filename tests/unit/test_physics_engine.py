from math import nan

import pytest

from core.physics_engine import PhysicsEngine

@pytest.fixture
def engine():
    """Engine with the offline default system (never hits the NASA API)."""
    return PhysicsEngine(nasa_system=False)

class TestStep:
    @pytest.mark.parametrize("multiplier", [0.5, 1.0, 2.5])
    def test_advances_time_by_dt_times_multiplier(self, engine, multiplier):
        # Act
        engine.step(multiplier)

        # Assert
        assert engine.get_sim_time() == pytest.approx(engine.dt * multiplier)

    @pytest.mark.parametrize("multiplier", [-1, 0, nan])
    def test_rejects_negative_multiplier(self, engine, multiplier):
        # Act & Assert
        with pytest.raises(ValueError, match="Speed multiplier cannot be negative"):
            engine.step(multiplier)

class TestSetTimeStep:
    def test_updates_dt(self, engine):
        # Arrange
        time_step = 0.5
        # Act
        engine.set_time_step(time_step)
        # Assert
        assert engine.dt == time_step

    @pytest.mark.parametrize("time_step", [-1, 0, nan])
    def test_rejects_non_positive_time_step(self, engine, time_step):
        # Act & Assert
        with pytest.raises(ValueError, match="Time step must be strictly greater than zero"):
            engine.set_time_step(time_step)
