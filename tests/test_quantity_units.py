"""Canonical SI display conversion and expression preservation."""
import pytest


def test_engineering_display_units_preserve_si_values_and_parameter_text():
    from elmerstudio.core.quantity_units import CHOICES, convert_literal

    assert float(convert_literal("1", "ML/d", "m^3/s")) == pytest.approx(1000/86400)
    assert float(convert_literal("1", "gal/min", "m^3/s")) == pytest.approx(.003785411784/60)
    assert float(convert_literal("32", "degF", "K")) == pytest.approx(273.15)
    assert convert_literal("P0 + 3[psi]", "Pa", "bar") == "P0 + 3[psi]"
    for canonical, choices in CHOICES.items():
        for _, unit in choices:
            assert float(convert_literal(convert_literal("123.45", canonical, unit), unit, canonical)) == pytest.approx(123.45)
