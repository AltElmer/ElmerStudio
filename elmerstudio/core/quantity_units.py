"""Display units for reviewed SI expression fields."""
from __future__ import annotations

import math
import re

from . import units

CHOICES = {
    "m^3/s": (("m³/s", "m^3/s"), ("m³/h", "m^3/h"), ("L/s", "L/s"), ("L/min", "L/min"),
              ("MLD", "ML/d"), ("US gpm", "gal/min")),
    "kg/s": (("kg/s", "kg/s"), ("kg/h", "kg/h"), ("g/s", "g/s")),
    "Pa": (("Pa", "Pa"), ("kPa", "kPa"), ("MPa", "MPa"), ("bar", "bar"), ("mbar", "mbar"), ("psi", "psi")),
    "m": (("m", "m"), ("cm", "cm"), ("mm", "mm"), ("µm", "um"), ("in", "in")),
    "nm": (("nm", "nm"), ("µm", "um"), ("mm", "mm")),
    "m/s": (("m/s", "m/s"), ("cm/s", "cm/s"), ("mm/s", "mm/s")),
    "s": (("s", "s"), ("ms", "ms"), ("min", "min"), ("h", "h")),
    "W": (("W", "W"), ("mW", "mW"), ("kW", "kW")),
    "W/m^2": (("W/m²", "W/m^2"), ("mW/cm²", "mW/cm^2")),
    "K": (("K", "K"), ("°C", "degC"), ("°F", "degF")),
}

_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def convert_literal(text, source, target):
    """Render a bare number in new units, leaving dimensioned/parameter expressions intact."""
    if source == target or not _NUMBER.fullmatch(str(text).strip()):
        return str(text)
    value = units.from_si(units.to_si(float(text), source), target)
    if not math.isfinite(value):
        raise units.ExprError("Physical quantity is outside the supported numerical range")
    return format(value, ".16g")
