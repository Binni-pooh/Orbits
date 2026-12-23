import math
import re

import pytest

from core.body_config import BodyConfig, validate_system_config

NUMERIC_ERROR = "numeric fields must be valid numbers"

def make(index=0, raw=None, count=2):
    """Thin wrapper so tests don't repeat positional magic arguments."""
    return BodyConfig.from_raw(index, raw or {}, count)

class TestApapsis:
    def test_elliptical_orbit(self):
        # Arrange
        body = BodyConfig(name="Planet", m=1e-6, a=2.0, e=0.25, inc=0.0)
        # Act
        apapsis = body.apapsis
        # Assert
        assert apapsis == pytest.approx(2.5)

class TestNormalizeColor:
    @pytest.mark.parametrize("color", ["#ABC", "AABBCC"])
    def test_normalizes_to_lowercase_long_hex(self, color):
        # Act
        normalized_color = BodyConfig.normalize_color(color, "#ffffff")
        # Assert
        assert normalized_color == "#aabbcc"

    @pytest.mark.parametrize("color", ["", None])
    def test_empty_uses_fallback(self, color):
        # Act
        normalized_color = BodyConfig.normalize_color(color, "#123456")
        # Assert
        assert normalized_color == "#123456"

    def test_invalid_hex_raises(self):
        # Arrange
        invalid_color = "#xyzxyz"
        # Act & Assert
        with pytest.raises(ValueError):
            BodyConfig.normalize_color(invalid_color, "#123456")

class TestFromRaw:
    def test_parses_strings_and_generates_default_name(self):
        # Arrange
        raw = {"name": " ", "m": "1.66e-7", "a": "0.387", "e": "0.205", "inc": "0.0", "primary": None}
        # Act
        body = BodyConfig.from_raw(1, raw, 2)
        # Assert
        assert body == BodyConfig(name="Body 1", m=1.66e-7, a=0.387, e=0.205, inc=0.0, primary=None)

    # ---- mass
    @pytest.mark.parametrize("m", ["-5", 0])
    def test_rejects_non_positive_mass(self, m):
        # Act & Assert
        with pytest.raises(ValueError, match="mass must be greater than zero"):
            make(raw={"m": m})

    # ---- eccentricity
    @pytest.mark.parametrize("e", [0.0, 0.999])
    def test_accepts_valid_eccentricity(self, e):
        # Arrange
        raw = {"e": e}
        # Act
        body = make(raw=raw)
        # Assert
        assert body.e == pytest.approx(e)

    @pytest.mark.parametrize("e", [1, -0.1])
    def test_rejects_out_of_range_eccentricity(self, e):
        # Act & Assert
        with pytest.raises(ValueError, match="eccentricity must be in"):
            make(raw={"e": e})

    # ---- inclination
    @pytest.mark.parametrize("inc", [math.pi, -math.pi])
    def test_accepts_boundary_inclination(self, inc):
        # Arrange
        raw = {"inc": inc}
        # Act
        body = make(raw=raw)
        # Assert
        assert body.inc == pytest.approx(inc)

    @pytest.mark.parametrize("inc", [math.pi + 0.01, -math.pi - 0.01], ids=["+pi+eps", "-pi-eps"])
    def test_rejects_out_of_range_inclination(self, inc):
        # Act & Assert
        with pytest.raises(ValueError, match="inclination must be between -pi and pi radians"):
            make(raw={"inc": inc})

    # ---- semi-major axis
    @pytest.mark.parametrize("index, a", [(0, 0), (0, 2), (1, 2)],
                             ids=["primary-zero", "primary-positive", "secondary-positive"])
    def test_accepts_valid_semi_major_axis(self, index, a):
        # Arrange
        raw = {"a": a}
        # Act
        body = make(index=index, raw=raw)
        # Assert
        assert body.a == pytest.approx(a)

    def test_non_primary_requires_positive_axis(self):
        # Act & Assert
        with pytest.raises(ValueError, match="non-primary body must have semi-major axis > 0"):
            make(index=1, raw={"a": 0})

    def test_rejects_negative_axis(self):
        # Act & Assert
        with pytest.raises(ValueError, match="semi-major axis cannot be negative"):
            make(index=0, raw={"a": -3})

    # ---- primary
    @pytest.mark.parametrize("primary", [0, 1])
    def test_accepts_valid_primary(self, primary):
        # Arrange
        raw = {"a": 1, "primary": primary}
        # Act
        body = make(index=2, raw=raw, count=3)
        # Assert
        assert body.primary == primary

    def test_primary_body_cannot_have_parent(self):
        # Arrange
        raw = {"primary": 1}
        # Act & Assert
        with pytest.raises(ValueError, match="primary body cannot have a parent primary"):
            make(raw=raw)

    @pytest.mark.parametrize("primary", [-3, 2, 5])
    def test_rejects_invalid_primary_index(self, primary):
        # Arrange
        raw = {"a": 1, "primary": primary}
        # Act & Assert
        with pytest.raises(ValueError, match="invalid primary index"):
            make(index=2, raw=raw, count=3)

    def test_rejects_non_numeric_primary(self):
        # Arrange
        raw = {"a": 1, "primary": "abc"}
        # Act & Assert
        with pytest.raises(ValueError, match="primary index must be an integer or empty"):
            make(index=2, raw=raw, count=3)

    # ---- non-numeric input, one test for all fields
    @pytest.mark.parametrize("field", ["m", "e", "inc", "a"])
    def test_rejects_non_numeric_values(self, field):
        # Arrange
        raw = {field: "abc"}
        # Act & Assert
        with pytest.raises(ValueError, match=re.escape(NUMERIC_ERROR)):
            make(raw=raw)


class TestValidateSystemConfig:
    def test_empty_config_raises(self):
        # Arrange
        empty_list = []
        # Act & Assert
        with pytest.raises(ValueError, match="System configuration cannot be empty"):
            validate_system_config(empty_list)