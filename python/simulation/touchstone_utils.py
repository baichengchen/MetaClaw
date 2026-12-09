"""Touchstone (.s1p, .s2p) file parser for RF measurement workflows.

Manual parser — no scikit-rf dependency required.  Handles:
  # Hz/GHz/MHz  S  MA/RI/DB  R  50  option lines
  MA = magnitude-angle (linear mag, degrees)
  RI = real-imaginary
  DB = dB magnitude, degrees
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

try:
    # scikit-rf uses np.typing during import; NumPy does not load it implicitly.
    import numpy.typing
    import skrf  # optional fast-path
    _SKRF_AVAILABLE = True
except ImportError:
    _SKRF_AVAILABLE = False


# ---------------------------------------------------------------------------
# Manual parser
# ---------------------------------------------------------------------------

def _parse_option_line(line: str) -> Tuple[float, str, str, float]:
    """Parse Touchstone option line: # <freq_unit> S <fmt> R <z0>
    Returns (freq_multiplier, param_type, fmt, z0).
    """
    parts = line.upper().split()
    freq_mult = 1.0
    fmt = "MA"
    z0 = 50.0
    param = "S"

    i = 1  # skip '#'
    if i < len(parts):
        unit = parts[i]
        if unit == "GHZ":
            freq_mult = 1e9
        elif unit == "MHZ":
            freq_mult = 1e6
        elif unit == "KHZ":
            freq_mult = 1e3
        else:
            freq_mult = 1.0  # Hz
        i += 1
    if i < len(parts):
        param = parts[i]; i += 1
    if i < len(parts):
        fmt = parts[i]; i += 1
    if i < len(parts) and parts[i] == "R" and i + 1 < len(parts):
        try:
            z0 = float(parts[i + 1])
        except ValueError:
            pass
    return freq_mult, param, fmt, z0


def _convert_pair(a: float, b: float, fmt: str) -> Tuple[float, float]:
    """Convert (a, b) from format fmt to (real, imag)."""
    if fmt == "RI":
        return a, b
    elif fmt == "MA":
        return a * math.cos(math.radians(b)), a * math.sin(math.radians(b))
    elif fmt == "DB":
        mag_lin = 10 ** (a / 20)
        return mag_lin * math.cos(math.radians(b)), mag_lin * math.sin(math.radians(b))
    return a, b


def parse_touchstone(file_path_or_content: str, is_content: bool = False) -> Dict:
    """Parse a Touchstone .s1p or .s2p file.

    Args:
        file_path_or_content: File path or raw file content string.
        is_content: If True, treat first arg as raw content.

    Returns:
        Dict with freq arrays, S-parameter arrays, impedance, smith data.
    """
    if is_content:
        lines = file_path_or_content.splitlines()
        n_ports_hint = None
    else:
        ext = os.path.splitext(file_path_or_content)[1].lower()
        if ext == ".s1p":
            n_ports_hint = 1
        elif ext == ".s2p":
            n_ports_hint = 2
        else:
            n_ports_hint = None
        with open(file_path_or_content, "r") as f:
            lines = f.read().splitlines()

    freq_mult = 1e9  # default GHz
    fmt = "MA"
    z0 = 50.0
    parameter_type = "S"
    option_line_seen = False
    parse_errors: List[str] = []
    data_row_count = 0

    freq_hz: List[float] = []
    s11_ri: List[Tuple[float, float]] = []
    s21_ri: List[Tuple[float, float]] = []
    s12_ri: List[Tuple[float, float]] = []
    s22_ri: List[Tuple[float, float]] = []
    n_ports_detected = 1

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("!"):
            continue
        if stripped.startswith("#"):
            freq_mult, parameter_type, fmt, z0 = _parse_option_line(stripped)
            option_line_seen = True
            continue

        try:
            nums = [float(x) for x in stripped.split()]
        except ValueError:
            parse_errors.append(f"line_{line_number}_contains_nonnumeric_data")
            continue
        data_row_count += 1

        if len(nums) == 3:
            # 1-port: freq  S11_a  S11_b
            freq_hz.append(nums[0] * freq_mult)
            s11_ri.append(_convert_pair(nums[1], nums[2], fmt))
            n_ports_detected = 1
        elif len(nums) == 9:
            # 2-port: freq  S11  S21  S12  S22  (each as a,b pair)
            freq_hz.append(nums[0] * freq_mult)
            s11_ri.append(_convert_pair(nums[1], nums[2], fmt))
            s21_ri.append(_convert_pair(nums[3], nums[4], fmt))
            s12_ri.append(_convert_pair(nums[5], nums[6], fmt))
            s22_ri.append(_convert_pair(nums[7], nums[8], fmt))
            n_ports_detected = 2
        else:
            parse_errors.append(
                f"line_{line_number}_unexpected_numeric_field_count_{len(nums)}"
            )

    # Derived quantities
    freq_ghz = [f / 1e9 for f in freq_hz]

    def to_db_phase(ri_list):
        db, phase = [], []
        for r, i in ri_list:
            mag = math.sqrt(r * r + i * i)
            db.append(round(20 * math.log10(max(mag, 1e-15)), 4))
            phase.append(round(math.degrees(math.atan2(i, r)), 4))
        return db, phase

    s11_db, s11_ph = to_db_phase(s11_ri)
    s11_real = [round(r, 6) for r, _ in s11_ri]
    s11_imag = [round(i, 6) for _, i in s11_ri]

    # Reflection coefficient gamma = S11 (already normalized)
    gamma_real = s11_real
    gamma_imag = s11_imag

    # Impedance from S11: Z = Z0*(1+S11)/(1-S11)
    z11_real, z11_imag = [], []
    for r, i in s11_ri:
        denom_r = (1 - r)
        denom_i = -i
        num_r = 1 + r
        num_i = i
        denom_mag2 = denom_r**2 + denom_i**2
        if denom_mag2 < 1e-30:
            denom_mag2 = 1e-30
        zr = z0 * (num_r * denom_r + num_i * denom_i) / denom_mag2
        zi = z0 * (num_i * denom_r - num_r * denom_i) / denom_mag2
        z11_real.append(round(zr, 4))
        z11_imag.append(round(zi, 4))

    # Smith chart data
    smith_data = []
    for k in range(len(freq_hz)):
        znr = z11_real[k] / z0
        zni = z11_imag[k] / z0
        smith_data.append({
            "freq_ghz": round(freq_ghz[k], 6),
            "S11_real": s11_real[k],
            "S11_imag": s11_imag[k],
            "Z_norm_real": round(znr, 5),
            "Z_norm_imag": round(zni, 5),
        })

    result: Dict[str, Any] = {
        "n_ports": n_ports_detected,
        "freq_hz": freq_hz,
        "freq_ghz": [round(f, 6) for f in freq_ghz],
        "S11_mag_db": s11_db,
        "S11_phase_deg": s11_ph,
        "S11_real": s11_real,
        "S11_imag": s11_imag,
        "Z11_real": z11_real,
        "Z11_imag": z11_imag,
        "gamma_real": gamma_real,
        "gamma_imag": gamma_imag,
        "smith_data": smith_data,
        "format": fmt,
        "parameter_type": parameter_type,
        "option_line_seen": option_line_seen,
        "parse_complete": not parse_errors and data_row_count == len(freq_hz),
        "parse_errors": parse_errors,
        "data_row_count": data_row_count,
        "z0": z0,
        "n_points": len(freq_hz),
        "S_matrices": [
            (
                [
                    [[s11_ri[index][0], s11_ri[index][1]]],
                ]
                if n_ports_detected == 1
                else [
                    [
                        [s11_ri[index][0], s11_ri[index][1]],
                        [s12_ri[index][0], s12_ri[index][1]],
                    ],
                    [
                        [s21_ri[index][0], s21_ri[index][1]],
                        [s22_ri[index][0], s22_ri[index][1]],
                    ],
                ]
            )
            for index in range(len(freq_hz))
        ],
    }

    if n_ports_detected == 2 and s21_ri:
        s21_db, s21_ph = to_db_phase(s21_ri)
        s12_db, s12_ph = to_db_phase(s12_ri)
        s22_db, s22_ph = to_db_phase(s22_ri)
        result["S21_mag_db"] = s21_db
        result["S21_phase_deg"] = s21_ph
        result["S21_real"] = [round(r, 6) for r, _ in s21_ri]
        result["S21_imag"] = [round(i, 6) for _, i in s21_ri]
        result["S12_mag_db"] = s12_db
        result["S12_phase_deg"] = s12_ph
        result["S12_real"] = [round(r, 6) for r, _ in s12_ri]
        result["S12_imag"] = [round(i, 6) for _, i in s12_ri]
        result["S22_mag_db"] = s22_db
        result["S22_phase_deg"] = s22_ph
        result["S22_real"] = [round(r, 6) for r, _ in s22_ri]
        result["S22_imag"] = [round(i, 6) for _, i in s22_ri]

    return result


def touchstone_summary(parsed: Dict) -> Dict:
    """Return summary metrics: min/max S11, resonance frequency, -10 dB bandwidth."""
    s11_db = parsed.get("S11_mag_db", [])
    freq_ghz = parsed.get("freq_ghz", [])
    if not s11_db or not freq_ghz:
        return {"error": "no data"}

    min_s11 = min(s11_db)
    max_s11 = max(s11_db)
    min_idx = s11_db.index(min_s11)
    resonance_ghz = freq_ghz[min_idx] if min_idx < len(freq_ghz) else None

    # -10 dB bandwidth
    threshold = -10.0
    below = [i for i, v in enumerate(s11_db) if v <= threshold]
    bw_ghz = None
    if len(below) >= 2:
        f_lo = freq_ghz[below[0]]
        f_hi = freq_ghz[below[-1]]
        bw_ghz = round(f_hi - f_lo, 6)

    summary: Dict[str, Any] = {
        "min_S11_db": round(min_s11, 2),
        "max_S11_db": round(max_s11, 2),
        "resonance_freq_ghz": round(resonance_ghz, 6) if resonance_ghz is not None else None,
        "bw_minus10db_ghz": bw_ghz,
        "n_points": parsed.get("n_points", 0),
        "freq_range_ghz": [round(freq_ghz[0], 6), round(freq_ghz[-1], 6)] if freq_ghz else None,
        "z0": parsed.get("z0", 50.0),
    }

    # S21 summary if 2-port
    s21_db = parsed.get("S21_mag_db")
    if s21_db:
        summary["S21_max_db"] = round(max(s21_db), 2)
        summary["S21_min_db"] = round(min(s21_db), 2)

    return summary
