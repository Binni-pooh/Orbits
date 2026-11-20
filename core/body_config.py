from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Union
import numpy as np
from matplotlib import colors as mcolors


@dataclass
class BodyConfig:
    """Represents and validates orbital and visual parameters for a single simulation body."""

    name: str
    m: float
    a: float
    e: float
    inc: float
    primary: Optional[int] = None
    color: Optional[str] = None

    @property
    def apapsis(self) -> float:
        """Return orbital apapsis distance in AU using semi-major axis and eccentricity."""
        return self.a * (1.0 + self.e)

    @staticmethod
    def normalize_color(raw_color: Optional[str], fallback_hex: str) -> str:
        """Normalize a user hex or color string to lowercase #rrggbb format."""
        if not raw_color:
            return fallback_hex
        cleaned = raw_color.strip()
        if cleaned and not cleaned.startswith("#") and len(cleaned) in (3, 6):
            cleaned = f"#{cleaned}"
        try:
            return mcolors.to_hex(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid color value '{raw_color}'.") from exc

    @classmethod
    def from_raw(
            cls,
            index: int,
            raw: Union["BodyConfig", Dict[str, object]],
            total_bodies: int,
            fallback_color: Optional[str] = None,
    ) -> "BodyConfig":
        """Parse and validate a BodyConfig instance or raw dictionary into a BodyConfig."""
        if isinstance(raw, cls):
            raw_dict: Dict[str, object] = {
                "name": raw.name,
                "m": raw.m,
                "a": raw.a,
                "e": raw.e,
                "inc": raw.inc,
                "primary": raw.primary,
                "color": raw.color,
            }
        else:
            raw_dict = raw

        name = str(raw_dict.get("name", f"Body {index}")).strip() or f"Body {index}"

        try:
            mass = float(raw_dict.get("m", 1.0))
            semi_major = float(raw_dict.get("a", 0.0))
            eccentricity = float(raw_dict.get("e", 0.0))
            inclination = float(raw_dict.get("inc", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Body {index} ({name}): numeric fields must be valid numbers.") from exc

        raw_primary = raw_dict.get("primary", None)
        if raw_primary is None or str(raw_primary).strip() == "":
            primary_idx: Optional[int] = None
        else:
            try:
                primary_idx = int(raw_primary)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Body {index} ({name}): primary index must be an integer or empty.") from exc

        cls._validate_values(
            index=index,
            name=name,
            mass=mass,
            semi_major_axis=semi_major,
            eccentricity=eccentricity,
            inclination=inclination,
            primary_idx=primary_idx,
            total_bodies=total_bodies,
        )

        raw_color = raw_dict.get("color", None)
        color_str = str(raw_color).strip() if raw_color is not None else ""
        normalized_color = (
            cls.normalize_color(color_str, fallback_color or "#ffffff")
            if color_str or fallback_color
            else None
        )

        return cls(
            name=name,
            m=mass,
            a=semi_major,
            e=eccentricity,
            inc=inclination,
            primary=primary_idx,
            color=normalized_color,
        )

    @staticmethod
    def _validate_values(
        index: int,
        name: str,
        mass: float,
        semi_major_axis: float,
        eccentricity: float,
        inclination: float,
        primary_idx: Optional[int],
        total_bodies: int,
    ) -> None:
        """Validate physical and hierarchical constraints for a body."""
        if mass <= 0.0:
            raise ValueError(f"Body {index} ({name}): mass must be greater than zero.")
        if semi_major_axis < 0.0:
            raise ValueError(f"Body {index} ({name}): semi-major axis cannot be negative.")
        if not (0.0 <= eccentricity < 1.0):
            raise ValueError(f"Body {index} ({name}): eccentricity must be in [0.0, 1.0).")
        if not (-np.pi <= inclination <= np.pi):
            raise ValueError(f"Body {index} ({name}): inclination must be between -pi and pi radians.")
        if index > 0 and semi_major_axis == 0.0:
            raise ValueError(f"Body {index} ({name}): non-primary body must have semi-major axis > 0.")
        if primary_idx is not None:
            if index == 0:
                raise ValueError(f"Body {index} ({name}): primary body cannot have a parent primary.")
            if not (0 <= primary_idx < total_bodies) or primary_idx == index:
                raise ValueError(f"Body {index} ({name}): invalid primary index {primary_idx}.")


def validate_system_config(bodies: Iterable[Dict[str, object]], default_colors: Optional[List[str]] = None) -> List[BodyConfig]:
    """Validate an entire system sequence and return typed BodyConfig objects."""
    raw_list = list(bodies)
    if not raw_list:
        raise ValueError("System configuration cannot be empty.")

    total = len(raw_list)
    validated: List[BodyConfig] = []
    for idx, item in enumerate(raw_list):
        fallback = default_colors[idx] if default_colors and idx < len(default_colors) else None
        validated.append(BodyConfig.from_raw(idx, item, total, fallback_color=fallback))
    return validated