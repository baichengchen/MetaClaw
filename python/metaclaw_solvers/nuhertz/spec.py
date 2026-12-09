"""Strict, YAML-compatible contract for the initial Nuhertz band-pass workflow."""
from __future__ import annotations

import math

ENGINE = "nuhertz_filtersolutions"
MIN_VERSIONS = {"lumped": "2025.1", "distributed": "2025.2"}
MAX_INPUT_BYTES = 8192
MAX_RESULT_BYTES = 4 * 1024 * 1024
MAX_NETLIST_BYTES = 2 * 1024 * 1024
MAX_RESPONSE_POINTS = 100_000


class NuhertzError(RuntimeError):
    """An expected public failure, with an HTTP status and stable error code."""

    def __init__(self, code: str, message: str, http_status: int = 422):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


def require(value, message):
    if not value:
        raise NuhertzError("invalid_spec", message)


def _number(value, name, lower, upper):
    require(type(value) in (int, float), f"{name} must be a finite number.")
    require(lower <= value <= upper and math.isfinite(value),
            f"{name} must be finite and between {lower:g} and {upper:g}.")
    return float(value)


def validate_kind(kind):
    require(isinstance(kind, str) and kind in MIN_VERSIONS,
            "design_kind must be lumped or distributed.")
    return kind


def validate_spec(raw):
    """Normalize the admitted subset; never ignore an unsupported input field.

    f0 is the geometric band center and bw is full bandwidth. The substrate
    name is a retained descriptive label; numerical material properties apply.
    """
    require(type(raw) is dict, "Nuhertz design spec must be a mapping.")
    require(all(isinstance(key, str) for key in raw), "Nuhertz field names must be strings.")
    common = {"design_kind", "filter_class", "filter_type", "order", "f0_hz", "bw_hz", "z0", "topology"}
    require(common <= set(raw), "Missing required fields: " + ", ".join(sorted(common - set(raw))))
    kind = validate_kind(raw["design_kind"])
    require(raw["filter_class"] == "band_pass", "Only band_pass is supported by this Nuhertz route.")
    require(isinstance(raw["filter_type"], str) and raw["filter_type"] in {"butterworth", "chebyshev_i"},
            "filter_type must be butterworth or chebyshev_i.")
    required = common | ({"ripple_db"} if raw["filter_type"] == "chebyshev_i" else set())
    if kind == "distributed":
        required |= {"substrate"}
    require(set(raw) == required, "Missing or unsupported Nuhertz fields: " + ", ".join(sorted(set(raw) ^ required)))
    topology = "ladder" if kind == "lumped" else "parallel_coupled"
    require(raw["topology"] == topology, f"{kind} requires topology={topology}.")
    require(type(raw["order"]) is int and 2 <= raw["order"] <= 12, "order must be an integer from 2 to 12.")
    require(raw["filter_type"] != "chebyshev_i" or raw["order"] % 2 == 1,
            "This equal-impedance native route supports Chebyshev I only at odd orders 3, 5, 7, 9 and 11. Choose an odd order or Butterworth.")
    spec = {key: raw[key] for key in ("design_kind", "filter_class", "filter_type", "order", "topology")}
    spec["f0_hz"] = _number(raw["f0_hz"], "f0_hz", 1, 1e12)
    spec["bw_hz"] = _number(raw["bw_hz"], "bw_hz", 1, spec["f0_hz"])
    spec["z0"] = _number(raw["z0"], "z0", 10, 200)
    if "ripple_db" in required:
        spec["ripple_db"] = _number(raw["ripple_db"], "ripple_db", 1e-6, 3)
    if kind == "distributed":
        substrate = raw["substrate"]
        require(type(substrate) is dict and set(substrate) == {"name", "er", "h_mm", "tand", "metal_thickness_um"},
                "substrate requires exactly name, er, h_mm, tand and metal_thickness_um.")
        name = substrate["name"]
        require(isinstance(name, str) and 1 <= len(name.strip()) <= 80 and
                all(c.isprintable() for c in name), "substrate.name must be a printable label of 1 to 80 characters.")
        spec["substrate"] = {
            "name": name.strip(),
            "er": _number(substrate["er"], "substrate.er", 1, 100),
            "h_mm": _number(substrate["h_mm"], "substrate.h_mm", .01, 50),
            "tand": _number(substrate["tand"], "substrate.tand", 0, 1),
            "metal_thickness_um": _number(substrate["metal_thickness_um"], "substrate.metal_thickness_um", .1, 1000),
        }
        require(spec["substrate"]["metal_thickness_um"] < spec["substrate"]["h_mm"] * 1000,
                "Conductor thickness must be less than dielectric height.")
    return spec


def band_edges(spec):
    half_bw = spec["bw_hz"] / 2
    midpoint = math.hypot(spec["f0_hz"], half_bw)
    return midpoint - half_bw, midpoint + half_bw
