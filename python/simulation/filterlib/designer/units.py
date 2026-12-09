"""Unit parsing and formatting for the MetaClaw Intelligent RF Filter Designer.

All physical quantities inside the designer are stored in standard SI units:
- Frequency: Hertz (Hz)
- Length: Metres (m)
- Impedance: Ohms (Ω)
- Decibels: dB (scalar float, e.g. return loss or attenuation)
- Time: Seconds (s)
- Area: Square metres (m²)

Missing units for dimensional quantities (frequency, length, time, area) and
ambiguous European-style comma decimal separators (e.g. '5,8 GHz') are strictly
rejected with `ContractError` to avoid silent physical scaling errors.
"""
from __future__ import annotations

import math
import re
from typing import Sequence

from .contracts import ContractError

# Allowed quantity kinds
QUANTITY_KINDS: Sequence[str] = ("frequency", "length", "impedance", "db", "time", "area")

# Frequency conversion factors to Hz
_FREQ_UNITS: dict[str, float] = {
    "hz": 1.0,
    "khz": 1.0e3,
    "mhz": 1.0e6,
    "ghz": 1.0e9,
    "thz": 1.0e12,
}

# Length conversion factors to m
_LENGTH_UNITS: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "mm": 1.0e-3,
    "millimeter": 1.0e-3,
    "millimeters": 1.0e-3,
    "millimetre": 1.0e-3,
    "millimetres": 1.0e-3,
    "um": 1.0e-6,
    "µm": 1.0e-6,  # U+00B5
    "\u03bc\u006d": 1.0e-6,  # U+03BC greek mu + m
    "micron": 1.0e-6,
    "microns": 1.0e-6,
    "micrometer": 1.0e-6,
    "micrometers": 1.0e-6,
    "micrometre": 1.0e-6,
    "micrometres": 1.0e-6,
    "mil": 25.4e-6,
    "mils": 25.4e-6,
    "thou": 25.4e-6,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    '"': 0.0254,
}

# Time conversion factors to s
_TIME_UNITS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 1.0e-3,
    "msec": 1.0e-3,
    "millisecond": 1.0e-3,
    "milliseconds": 1.0e-3,
    "us": 1.0e-6,
    "µs": 1.0e-6,
    "\u03bc\u0073": 1.0e-6,
    "usec": 1.0e-6,
    "microsecond": 1.0e-6,
    "microseconds": 1.0e-6,
    "ns": 1.0e-9,
    "nsec": 1.0e-9,
    "nanosecond": 1.0e-9,
    "nanoseconds": 1.0e-9,
    "ps": 1.0e-12,
    "psec": 1.0e-12,
    "picosecond": 1.0e-12,
    "picoseconds": 1.0e-12,
}

# Area conversion factors to m²
_AREA_UNITS: dict[str, float] = {
    "m2": 1.0,
    "m^2": 1.0,
    "m²": 1.0,
    "sq m": 1.0,
    "sqm": 1.0,
    "cm2": 1.0e-4,
    "cm^2": 1.0e-4,
    "cm²": 1.0e-4,
    "sq cm": 1.0e-4,
    "mm2": 1.0e-6,
    "mm^2": 1.0e-6,
    "mm²": 1.0e-6,
    "sq mm": 1.0e-6,
    "in2": 0.0254 ** 2,
    "in^2": 0.0254 ** 2,
    "in²": 0.0254 ** 2,
    "sq in": 0.0254 ** 2,
    "mil2": (25.4e-6) ** 2,
    "mil^2": (25.4e-6) ** 2,
    "mil²": (25.4e-6) ** 2,
    "sq mil": (25.4e-6) ** 2,
}

_FLOAT_PATTERN = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*)$")


def _check_no_comma(text: str) -> None:
    if "," in text:
        raise ContractError(
            f"Ambiguous number format in {text!r}: comma decimal separator is not permitted; use period '.'"
        )


def _parse_float(num_str: str, full_text: str) -> float:
    try:
        val = float(num_str)
    except (ValueError, TypeError) as exc:
        raise ContractError(f"Could not parse numeric value {num_str!r} in {full_text!r}") from exc
    if not math.isfinite(val):
        raise ContractError(f"Value must be finite; got {val} in {full_text!r}")
    return val


def parse_quantity(text: str, kind: str) -> float:
    """Parse a physical quantity string into SI units.

    Parameters
    ----------
    text : str
        Input string (e.g. "5.8 GHz", "0.762 mm", "50 ohm", "0.1 ns", "20x10 mm").
    kind : str
        One of "frequency", "length", "impedance", "db", "time", "area".

    Returns
    -------
    float
        Parsed magnitude in SI units.

    Raises
    ------
    ContractError
        If text contains ambiguous comma separators, missing required units,
        unknown units, unphysical negative values, or non-finite numbers.
    """
    if not isinstance(text, str):
        raise ContractError(f"Quantity text must be a string; got {type(text).__name__}")
    s = text.strip()
    if not s:
        raise ContractError(f"Cannot parse empty quantity string for kind {kind!r}")
    _check_no_comma(s)

    k = kind.lower().strip()
    if k not in QUANTITY_KINDS:
        raise ContractError(f"Unknown quantity kind {kind!r}; allowed: {', '.join(QUANTITY_KINDS)}")

    # 1. Area: may be a dimension expression like "20x10 mm" or single "200 mm²"
    if k == "area":
        # Check for dimension expression: e.g. "20x10 mm", "20 x 10 mm", "20mm x 10mm"
        dim_match = re.match(
            r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Zµ\u03bc\"]*)\s*[xX*×]\s*"
            r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Zµ\u03bc\"]*)$",
            s,
        )
        if dim_match:
            n1_str, u1, n2_str, u2 = dim_match.groups()
            u1 = u1.strip()
            u2 = u2.strip()
            # If u1 is empty, inherit from u2 (e.g. "20 x 10 mm")
            if not u1 and u2:
                u1 = u2
            elif u1 and not u2:
                u2 = u1
            elif not u1 and not u2:
                raise ContractError(f"Missing units in area dimension expression {s!r}")

            l1 = parse_quantity(f"{n1_str} {u1}", "length")
            l2 = parse_quantity(f"{n2_str} {u2}", "length")
            if l1 <= 0 or l2 <= 0:
                raise ContractError(f"Dimensions must be positive; got {l1} x {l2} in {s!r}")
            return l1 * l2

        # Standard area quantity with unit
        m = _FLOAT_PATTERN.match(s)
        if not m:
            raise ContractError(f"Cannot parse area quantity from {s!r}")
        num_part, unit_part = m.groups()
        unit_clean = unit_part.strip().lower()
        if not unit_clean:
            raise ContractError(f"Missing unit for area in {s!r}")
        scale = _AREA_UNITS.get(unit_clean)
        if scale is None:
            raise ContractError(f"Unknown area unit {unit_part!r} in {s!r}")
        val = _parse_float(num_part, s)
        if val <= 0:
            raise ContractError(f"Area must be strictly positive; got {val} in {s!r}")
        return val * scale

    # 2. Other quantities: split into number and unit
    m = _FLOAT_PATTERN.match(s)
    if not m:
        raise ContractError(f"Could not parse numeric quantity from {s!r}")
    num_part, unit_part = m.groups()
    val = _parse_float(num_part, s)
    unit_clean = unit_part.strip().lower()

    if k == "frequency":
        if not unit_clean:
            raise ContractError(f"Missing unit for frequency in {s!r} (must specify Hz, kHz, MHz, GHz, or THz)")
        scale = _FREQ_UNITS.get(unit_clean)
        if scale is None:
            raise ContractError(f"Unknown frequency unit {unit_part!r} in {s!r}")
        if val <= 0:
            raise ContractError(f"Frequency must be strictly positive; got {val} in {s!r}")
        return val * scale

    elif k == "length":
        if not unit_clean:
            raise ContractError(f"Missing unit for length in {s!r} (must specify m, mm, um, mil, in, or thou)")
        scale = _LENGTH_UNITS.get(unit_clean)
        if scale is None:
            raise ContractError(f"Unknown length unit {unit_part!r} in {s!r}")
        if val <= 0:
            raise ContractError(f"Length must be strictly positive; got {val} in {s!r}")
        return val * scale

    elif k == "impedance":
        if unit_clean:
            # strip common impedance symbols
            clean = unit_clean.replace("ω", "ohm").replace("Ω", "ohm")
            if clean not in ("ohm", "ohms"):
                raise ContractError(f"Unknown impedance unit {unit_part!r} in {s!r}")
        if val <= 0:
            raise ContractError(f"Impedance must be strictly positive; got {val} in {s!r}")
        return val

    elif k == "db":
        if unit_clean and unit_clean != "db":
            raise ContractError(f"Unknown decibel unit {unit_part!r} in {s!r}")
        return val

    elif k == "time":
        if not unit_clean:
            raise ContractError(f"Missing unit for time in {s!r} (must specify s, ms, us, ns, or ps)")
        scale = _TIME_UNITS.get(unit_clean)
        if scale is None:
            raise ContractError(f"Unknown time unit {unit_part!r} in {s!r}")
        if val < 0:
            raise ContractError(f"Time cannot be negative; got {val} in {s!r}")
        return val * scale

    raise ContractError(f"Unhandled quantity kind {kind!r}")


def format_quantity(value: float, kind: str) -> str:
    """Format an SI float into a compact, human-readable string with units.

    Parameters
    ----------
    value : float
        Numerical value in SI units.
    kind : str
        One of "frequency", "length", "impedance", "db", "time", "area".

    Returns
    -------
    str
        Formatted quantity string.
    """
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError(f"Value must be a finite number; got {value!r}")

    k = kind.lower().strip()
    if k not in QUANTITY_KINDS:
        raise ContractError(f"Unknown quantity kind {kind!r}")

    def _fmt(num: float) -> str:
        # Avoid trailing zeros in e.g. 5.0 -> 5
        s = f"{num:.4g}"
        return s

    if k == "frequency":
        v = abs(value)
        if v >= 1.0e12:
            return f"{_fmt(value / 1.0e12)} THz"
        if v >= 1.0e9:
            return f"{_fmt(value / 1.0e9)} GHz"
        if v >= 1.0e6:
            return f"{_fmt(value / 1.0e6)} MHz"
        if v >= 1.0e3:
            return f"{_fmt(value / 1.0e3)} kHz"
        return f"{_fmt(value)} Hz"

    elif k == "length":
        v = abs(value)
        if v < 1.0e-6:
            return f"{_fmt(value * 1.0e9)} nm"
        if v < 1.0e-4:
            return f"{_fmt(value * 1.0e6)} µm"
        if v < 1.0:
            return f"{_fmt(value * 1.0e3)} mm"
        return f"{_fmt(value)} m"

    elif k == "impedance":
        return f"{_fmt(value)} Ω"

    elif k == "db":
        return f"{_fmt(value)} dB"

    elif k == "time":
        v = abs(value)
        if v < 1.0e-9:
            return f"{_fmt(value * 1.0e12)} ps"
        if v < 1.0e-6:
            return f"{_fmt(value * 1.0e9)} ns"
        if v < 1.0e-3:
            return f"{_fmt(value * 1.0e6)} µs"
        if v < 1.0:
            return f"{_fmt(value * 1.0e3)} ms"
        return f"{_fmt(value)} s"

    elif k == "area":
        v = abs(value)
        if v < 1.0e-2:
            return f"{_fmt(value * 1.0e6)} mm²"
        if v < 1.0:
            return f"{_fmt(value * 1.0e4)} cm²"
        return f"{_fmt(value)} m²"

    raise ContractError(f"Unhandled quantity kind {kind!r}")
