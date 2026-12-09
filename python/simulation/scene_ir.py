"""Scene IR — room/building-scale intermediate representation for RF propagation.

Describes environments at metre scale: rooms, walls, transmitters, receivers,
RIS panels, obstacles, and frequency.  Analogous to geometry_ir.py (mm-scale
unit cells) but for system-level Sionna RT / analytical far-field simulation.

Usage::

    from scene_ir import validate_scene_ir, WALL_MATERIALS

    ops = [
        {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3},
        {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20},
        {"op": "ris", "pos": [5, 0.05, 2], "rows": 16, "cols": 16},
        {"op": "rx", "pos": [8, 6, 1]},
        {"op": "frequency", "center_ghz": 60},
    ]
    errors = validate_scene_ir(ops)
"""

from __future__ import annotations
import math
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Material database (building materials for RF propagation)
# ---------------------------------------------------------------------------
WALL_MATERIALS: Dict[str, Dict[str, float]] = {
    "concrete":     {"eps_r": 5.31, "sigma": 0.0326, "loss_db_per_m": 12.0},
    "brick":        {"eps_r": 3.75, "sigma": 0.038,  "loss_db_per_m": 8.0},
    "drywall":      {"eps_r": 2.94, "sigma": 0.0116, "loss_db_per_m": 3.5},
    "plasterboard": {"eps_r": 2.73, "sigma": 0.0085, "loss_db_per_m": 3.0},
    "glass":        {"eps_r": 6.27, "sigma": 0.0043, "loss_db_per_m": 2.5},
    "wood":         {"eps_r": 1.99, "sigma": 0.012,  "loss_db_per_m": 4.0},
    "metal":        {"eps_r": 1.0,  "sigma": 1e7,    "loss_db_per_m": 50.0},
    "ceiling_tile": {"eps_r": 1.50, "sigma": 0.002,  "loss_db_per_m": 1.5},
    "carpet":       {"eps_r": 1.30, "sigma": 0.001,  "loss_db_per_m": 0.5},
    "marble":       {"eps_r": 6.0,  "sigma": 0.02,   "loss_db_per_m": 5.0},
}

ANTENNA_TYPES = {"omni", "patch", "dipole", "horn", "isotropic", "sector"}

OBSTACLE_TYPES = {
    "desk":    {"default_size": [1.5, 0.8, 0.75], "material": "wood"},
    "table":   {"default_size": [2.0, 1.0, 0.75], "material": "wood"},
    "pillar":  {"default_size": [0.4, 0.4, 3.0],  "material": "concrete"},
    "shelf":   {"default_size": [1.0, 0.4, 2.0],  "material": "wood"},
    "cabinet": {"default_size": [0.6, 0.5, 1.8],  "material": "metal"},
    "person":  {"default_size": [0.4, 0.3, 1.7],  "material": "water_body"},
    "server_rack": {"default_size": [0.6, 1.0, 2.0], "material": "metal"},
    "partition":   {"default_size": [2.0, 0.1, 1.5], "material": "drywall"},
    "window":  {"default_size": [1.5, 0.05, 1.2],  "material": "glass"},
}

SCENE_OPS = {
    "room", "wall", "floor", "ceiling",
    "tx", "rx", "ris",
    "obstacle",
    "frequency",
    "config",
}

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_scene_ir(ops: List[Dict[str, Any]]) -> List[str]:
    """Validate a scene IR operation list. Returns list of error strings."""
    errors: List[str] = []
    has_room = False
    has_tx = False
    has_rx = False
    has_freq = False
    tx_count = 0
    rx_count = 0
    ris_count = 0

    for i, op in enumerate(ops):
        if not isinstance(op, dict) or "op" not in op:
            errors.append(f"Op {i}: missing 'op' field")
            continue

        kind = op["op"]
        if kind not in SCENE_OPS:
            errors.append(f"Op {i}: unknown op '{kind}'. Valid: {sorted(SCENE_OPS)}")
            continue

        if kind == "room":
            has_room = True
            for key in ("width_m", "length_m", "height_m"):
                val = op.get(key)
                if val is not None and (not isinstance(val, (int, float)) or val <= 0):
                    errors.append(f"Op {i}: room.{key} must be positive number, got {val}")
            mat = op.get("wall_material", "concrete")
            if mat not in WALL_MATERIALS:
                errors.append(f"Op {i}: unknown wall_material '{mat}'. Valid: {sorted(WALL_MATERIALS)}")

        elif kind == "tx":
            has_tx = True
            tx_count += 1
            pos = op.get("pos")
            if not isinstance(pos, list) or len(pos) != 3:
                errors.append(f"Op {i}: tx.pos must be [x, y, z], got {pos}")
            ant = op.get("antenna_type", "omni")
            if ant not in ANTENNA_TYPES:
                errors.append(f"Op {i}: unknown antenna_type '{ant}'")

        elif kind == "rx":
            has_rx = True
            rx_count += 1
            pos = op.get("pos")
            if not isinstance(pos, list) or len(pos) != 3:
                errors.append(f"Op {i}: rx.pos must be [x, y, z], got {pos}")

        elif kind == "ris":
            ris_count += 1
            pos = op.get("pos")
            if not isinstance(pos, list) or len(pos) != 3:
                errors.append(f"Op {i}: ris.pos must be [x, y, z], got {pos}")
            rows = op.get("rows", 16)
            cols = op.get("cols", 16)
            if not isinstance(rows, int) or rows < 1:
                errors.append(f"Op {i}: ris.rows must be positive int")
            if not isinstance(cols, int) or cols < 1:
                errors.append(f"Op {i}: ris.cols must be positive int")

        elif kind == "obstacle":
            pos = op.get("pos")
            if not isinstance(pos, list) or len(pos) != 3:
                errors.append(f"Op {i}: obstacle.pos must be [x, y, z]")
            otype = op.get("type", "desk")
            if otype not in OBSTACLE_TYPES and "size" not in op:
                errors.append(f"Op {i}: unknown obstacle type '{otype}' and no size given")

        elif kind == "frequency":
            has_freq = True
            ghz = op.get("center_ghz")
            if ghz is not None and (not isinstance(ghz, (int, float)) or ghz <= 0):
                errors.append(f"Op {i}: frequency.center_ghz must be positive")

    if not has_room:
        errors.append("Missing 'room' op — scene must define a room")
    if not has_tx:
        errors.append("Missing 'tx' op — scene must have at least one transmitter")
    if not has_freq:
        errors.append("Missing 'frequency' op")

    return errors


# ---------------------------------------------------------------------------
# Scene parameter extraction
# ---------------------------------------------------------------------------

def extract_scene_params(ops: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract structured parameters from scene IR for simulation."""
    params: Dict[str, Any] = {
        "room": None,
        "txs": [],
        "rxs": [],
        "ris_panels": [],
        "obstacles": [],
        "frequency_ghz": 60.0,
        "wall_material": "concrete",
    }

    for op in ops:
        kind = op.get("op")
        if kind == "room":
            params["room"] = {
                "width_m": op.get("width_m", 10),
                "length_m": op.get("length_m", 8),
                "height_m": op.get("height_m", 3),
            }
            params["wall_material"] = op.get("wall_material", "concrete")

        elif kind == "tx":
            params["txs"].append({
                "pos": op.get("pos", [0, 0, 2.5]),
                "power_dbm": op.get("power_dbm", 20),
                "antenna_type": op.get("antenna_type", "omni"),
            })

        elif kind == "rx":
            params["rxs"].append({
                "pos": op.get("pos", [5, 5, 1.0]),
                "sensitivity_dbm": op.get("sensitivity_dbm", -70),
                "antenna_type": op.get("antenna_type", "omni"),
            })

        elif kind == "ris":
            params["ris_panels"].append({
                "pos": op.get("pos", [0, 0, 2]),
                "orientation": op.get("orientation", [0, 0, 0]),
                "rows": op.get("rows", 16),
                "cols": op.get("cols", 16),
                "element_spacing_wl": op.get("element_spacing_wl", 0.5),
            })

        elif kind == "obstacle":
            otype = op.get("type", "desk")
            defaults = OBSTACLE_TYPES.get(otype, {})
            params["obstacles"].append({
                "type": otype,
                "pos": op.get("pos", [0, 0, 0]),
                "size": op.get("size", defaults.get("default_size", [1, 1, 1])),
                "material": op.get("material", defaults.get("material", "wood")),
            })

        elif kind == "frequency":
            params["frequency_ghz"] = op.get("center_ghz", 60.0)

    return params


def compute_analytical_path_gain(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute analytical far-field path gain for TX→RX and TX→RIS→RX.

    Uses the same model as sionna_integration.py analytical fallback:
    PG_RIS = (N * lambda / 4pi)^2 / (d_tx_ris * d_ris_rx)^2
    PG_LOS = (lambda / 4pi*d)^2
    """
    c = 299792458.0  # m/s
    freq_hz = params["frequency_ghz"] * 1e9
    wavelength = c / freq_hz
    results = []

    for tx in params["txs"]:
        for rx in params.get("rxs", []):
            tx_pos = tx["pos"]
            rx_pos = rx["pos"]

            # LOS distance
            d_los = math.sqrt(sum((a - b) ** 2 for a, b in zip(tx_pos, rx_pos)))
            if d_los < 0.01:
                d_los = 0.01

            # Free-space path loss (linear)
            fspl_linear = (wavelength / (4 * math.pi * d_los)) ** 2
            pg_los_db = 10 * math.log10(fspl_linear) if fspl_linear > 0 else -200

            entry = {
                "tx_pos": tx_pos,
                "rx_pos": rx_pos,
                "d_los_m": round(d_los, 3),
                "pg_los_db": round(pg_los_db, 2),
                "ris_paths": [],
            }

            # RIS-assisted paths
            for ris in params.get("ris_panels", []):
                ris_pos = ris["pos"]
                n_elements = ris["rows"] * ris["cols"]

                d_tx_ris = math.sqrt(sum((a - b) ** 2 for a, b in zip(tx_pos, ris_pos)))
                d_ris_rx = math.sqrt(sum((a - b) ** 2 for a, b in zip(ris_pos, rx_pos)))
                if d_tx_ris < 0.01:
                    d_tx_ris = 0.01
                if d_ris_rx < 0.01:
                    d_ris_rx = 0.01

                # RIS path gain (ideal phase alignment)
                pg_ris_linear = (n_elements * wavelength / (4 * math.pi)) ** 2 / (d_tx_ris * d_ris_rx) ** 2
                pg_ris_db = 10 * math.log10(pg_ris_linear) if pg_ris_linear > 0 else -200

                entry["ris_paths"].append({
                    "ris_pos": ris_pos,
                    "n_elements": n_elements,
                    "d_tx_ris_m": round(d_tx_ris, 3),
                    "d_ris_rx_m": round(d_ris_rx, 3),
                    "pg_ris_db": round(pg_ris_db, 2),
                })

            # Total (coherent sum of LOS + best RIS)
            total_linear = fspl_linear
            for rp in entry["ris_paths"]:
                total_linear += 10 ** (rp["pg_ris_db"] / 10)
            entry["pg_total_db"] = round(10 * math.log10(total_linear) if total_linear > 0 else -200, 2)

            results.append(entry)

    return {
        "frequency_ghz": params["frequency_ghz"],
        "wavelength_m": round(wavelength, 6),
        "paths": results,
    }


def compute_coverage_map(params: Dict[str, Any], grid_step_m: float = 0.5,
                          height_m: float = 1.0) -> Dict[str, Any]:
    """Compute received power heatmap on a floor-level grid.

    For each grid point (x, y, height_m):
    - Compute LOS path gain from each TX (free-space)
    - Compute best RIS-assisted path gain
    - Record best total dBm at that point

    Returns a 2-D grid of power values in dBm.
    """
    c = 299792458.0
    freq_hz = params["frequency_ghz"] * 1e9
    wavelength = c / freq_hz if freq_hz > 0 else 0.01

    room = params.get("room") or {}
    width_m = room.get("width_m", 10.0)
    length_m = room.get("length_m", 8.0)

    # Grid coordinates
    xs = []
    x = 0.0
    while x <= width_m:
        xs.append(round(x, 4))
        x += grid_step_m
    ys = []
    y = 0.0
    while y <= length_m:
        ys.append(round(y, 4))
        y += grid_step_m

    n_x = len(xs)
    n_y = len(ys)

    # Reference TX power (dBm) — use first TX
    txs = params.get("txs", [])
    tx_power_dbm = txs[0]["power_dbm"] if txs else 20.0

    # Pre-allocate grids
    power_los = [[None] * n_x for _ in range(n_y)]
    power_ris = [[None] * n_x for _ in range(n_y)]
    power_total = [[None] * n_x for _ in range(n_y)]

    ris_panels = params.get("ris_panels", [])

    for row_idx, gy in enumerate(ys):
        for col_idx, gx in enumerate(xs):
            gpt = [gx, gy, height_m]

            # LOS: sum of path gains from all TXs
            los_linear_sum = 0.0
            for tx in txs:
                tx_pos = tx["pos"]
                d = math.sqrt(sum((a - b) ** 2 for a, b in zip(tx_pos, gpt)))
                if d < 0.01:
                    d = 0.01
                pg_lin = (wavelength / (4 * math.pi * d)) ** 2
                los_linear_sum += pg_lin

            pg_los_db = 10 * math.log10(los_linear_sum) if los_linear_sum > 0 else -300
            power_los[row_idx][col_idx] = round(tx_power_dbm + pg_los_db, 2)

            # RIS-assisted path: best path through any RIS panel from any TX
            best_ris_linear = 0.0
            for tx in txs:
                tx_pos = tx["pos"]
                for ris in ris_panels:
                    ris_pos = ris["pos"]
                    n_elem = ris["rows"] * ris["cols"]
                    d_tx_ris = math.sqrt(sum((a - b) ** 2 for a, b in zip(tx_pos, ris_pos)))
                    d_ris_rx = math.sqrt(sum((a - b) ** 2 for a, b in zip(ris_pos, gpt)))
                    if d_tx_ris < 0.01:
                        d_tx_ris = 0.01
                    if d_ris_rx < 0.01:
                        d_ris_rx = 0.01
                    pg_ris_lin = (n_elem * wavelength / (4 * math.pi)) ** 2 / (d_tx_ris * d_ris_rx) ** 2
                    best_ris_linear += pg_ris_lin

            pg_ris_db = 10 * math.log10(best_ris_linear) if best_ris_linear > 0 else -300
            power_ris[row_idx][col_idx] = round(tx_power_dbm + pg_ris_db, 2)

            # Total (coherent sum)
            total_linear = los_linear_sum + best_ris_linear
            pg_total_db = 10 * math.log10(total_linear) if total_linear > 0 else -300
            power_total[row_idx][col_idx] = round(tx_power_dbm + pg_total_db, 2)

    # Coverage percentage above -70 dBm
    threshold = -70.0
    total_pts = n_x * n_y
    above = sum(
        1 for row in power_total for v in row if v is not None and v >= threshold
    )
    coverage_pct = round(100.0 * above / total_pts, 2) if total_pts > 0 else 0.0

    return {
        "grid_x": xs,
        "grid_y": ys,
        "width_m": width_m,
        "length_m": length_m,
        "grid_step_m": grid_step_m,
        "height_m": height_m,
        "power_los_dbm": power_los,
        "power_ris_dbm": power_ris,
        "power_total_dbm": power_total,
        "tx_power_dbm": tx_power_dbm,
        "coverage_above_minus70_pct": coverage_pct,
        "n_grid_x": n_x,
        "n_grid_y": n_y,
    }
