import unittest

import numpy as np
import pytest

from core.body_config import BodyConfig, validate_system_config


class TestPhysicsEngine(unittest.TestCase):

    def test_apapsis_for_elliptical_orbit(self):
        # Arrange
        body = BodyConfig(name="Planet", m=1e-6, a=2.0, e=0.25, inc=0.0)

        # Act
        result = body.apapsis

        # Assert
        assert result == pytest.approx(2.5)

    def test_normalize_color(self):
        # Arrange
        color1, color2 = "#ABC", "AABBCC"

        # Act
        result1 = BodyConfig.normalize_color(color1, "#ffffff")
        result2 = BodyConfig.normalize_color(color2, "#ffffff")

        # Assert
        assert result1 == "#aabbcc" and result2 == "#aabbcc"

    def test_normalize_color_fallback(self):
        # Arrange
        color1 = ""

        # Act
        result1 = BodyConfig.normalize_color(color1, "#123456")

        # Assert
        assert result1 == "#123456"

    def test_normalize_color_wrong(self):
        # Arrange
        color1 = "#xyzxyz"

        # Act & Assert
        with self.assertRaises(ValueError):
            BodyConfig.normalize_color(color1, "#123456")

    def test_from_raw(self):
        # Arrange
        raw = {"name": " ", "m": "1.66e-7", "a": "0.387", "e": "0.205", "inc": "0.0", "primary": None}

        # Act
        body = BodyConfig.from_raw(1, raw, 2)

        # Assert
        assert BodyConfig(name="Body 1", m=1.66e-7, a=0.387, e=0.205, inc=0.0, primary=None) == body

    def test_from_raw_different_mass(self):
        # Arrange
        raw_negative = {"m": "-5"}
        raw_zero = {"m": 0}
        raw_literal = {"m": "abc"}

        # Act & Assert
        with self.assertRaisesRegex(ValueError, f"mass must be greater than zero"):
            BodyConfig.from_raw(0, raw_negative, 2)
            with self.assertRaisesRegex(ValueError, f"mass must be greater than zero"):
                BodyConfig.from_raw(0, raw_zero, 2)
                with self.assertRaisesRegex(ValueError, f"numeric fields must be valid numbers"):
                    BodyConfig.from_raw(0, raw_literal, 2)

    def test_from_raw_different_e(self):
        # Arrange
        raw_zero = {"e": 0.0}
        raw_big = {"e": 0.999}
        raw_one = {"e": 1}
        raw_negative = {"e": -0.1}
        raw_literal = {"e": "abc"}

        # Act
        BodyConfig.from_raw(0, raw_zero, 2)
        BodyConfig.from_raw(0, raw_big, 2)

        # Assert
        with self.assertRaisesRegex(ValueError, f"eccentricity must be in"):
            BodyConfig.from_raw(0, raw_one, 2)
            with self.assertRaisesRegex(ValueError, f"eccentricity must be in"):
                BodyConfig.from_raw(0, raw_negative, 2)
                with self.assertRaisesRegex(ValueError, f"numeric fields must be valid numbers"):
                    BodyConfig.from_raw(0, raw_literal, 2)

    def test_from_raw_different_inc(self):
        # Arrange
        raw_pi = {"inc": np.pi}
        raw_minus_pi = {"inc": -np.pi}
        raw_pi_plus = {"inc": np.pi+0.01}
        raw_minus_pi_minus = {"inc": -np.pi-0.01}
        raw_literal = {"inc": "abc"}

        # Act
        BodyConfig.from_raw(0, raw_pi, 2)
        BodyConfig.from_raw(0, raw_minus_pi, 2)

        # Assert
        with self.assertRaisesRegex(ValueError, "inclination must be between -pi and pi radians"):
            BodyConfig.from_raw(0, raw_pi_plus, 2)
            with self.assertRaisesRegex(ValueError, "inclination must be between -pi and pi radians"):
                BodyConfig.from_raw(0, raw_minus_pi_minus, 2)
                with self.assertRaisesRegex(ValueError, f"numeric fields must be valid numbers."):
                    BodyConfig.from_raw(0, raw_literal, 2)

    def test_from_raw_different_a(self):
        # Arrange
        raw_zero = {"a": 0}
        raw_plus = {"a": 2}
        raw_minus = {"a": -3}
        raw_literal = {"a": "abc"}

        # Act
        BodyConfig.from_raw(0, raw_zero, 2)
        BodyConfig.from_raw(0, raw_plus, 2)
        BodyConfig.from_raw(1, raw_plus, 2)

        # Assert
        with self.assertRaisesRegex(ValueError, "non-primary body must have semi-major axis > 0"):
            BodyConfig.from_raw(1, raw_zero, 2)
            with self.assertRaisesRegex(ValueError, "semi-major axis cannot be negative"):
                BodyConfig.from_raw(0, raw_minus, 2)
                with self.assertRaisesRegex(ValueError, f"numeric fields must be valid numbers."):
                    BodyConfig.from_raw(0, raw_literal, 2)

    def test_from_raw_different_primary(self):
        # Arrange
        raw_zero = {"a": 1, "primary": 0}
        raw_one = {"a": 1, "primary": 1}
        raw_big = {"a": 1, "primary": 5}
        raw_minus = {"a": 1, "primary": -3}
        raw_literal = {"a": 1, "primary": "adv"}

        # Act
        BodyConfig.from_raw(2, raw_zero, 3)
        BodyConfig.from_raw(2, raw_one, 3)

        # Assert
        with self.assertRaisesRegex(ValueError, "primary body cannot have a parent primary"):
            BodyConfig.from_raw(0, raw_one, 2)
            with self.assertRaisesRegex(ValueError, "invalid primary index"):
                BodyConfig.from_raw(2, raw_minus, 2)
                with self.assertRaisesRegex(ValueError, "invalid primary index"):
                    BodyConfig.from_raw(2, raw_big, 2)
                    with self.assertRaisesRegex(ValueError, f"numeric fields must be valid numbers."):
                        BodyConfig.from_raw(0, raw_literal, 2)

    def test_validate_system_config_empty(self):
        # Assert
        with self.assertRaisesRegex(ValueError, "System configuration cannot be empty"):
            validate_system_config([])

if __name__ == "__main__":
    unittest.main()