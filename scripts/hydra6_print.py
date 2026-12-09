"""Build the FIL-005 printed-dielectric handoff for the retained Hydra-6 PCB."""

from __future__ import annotations

import argparse
from configparser import ConfigParser
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from metaclaw_core.geometry.mesh_export import write_3mf
from simulation.filterlib import branched_studio as studio, hydra_pcb, hydra_pcb_cad as cad
from simulation.filterlib.hydra_pcb_reference import engine_touchstone


REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "python/simulation/fixtures/hydra6_pcb_searched_design.json"
RF_BAND_HZ = (2342048320.5702543, 2542048320.570254)
MAX_INSERTION_LOSS_DB = 3.0
MIN_RETURN_LOSS_DB = 10.0
RF_SWEEP_POINTS = 1601
EDGE_SERIALIZATION_TOL_HZ = 1e-6
PROFILE_NAMES = {
    "printer": "Original Prusa MK4 0.8 nozzle",
    "print": "0.40mm QUALITY @MK4 0.8",
    "filament": "Prusament PLA @PG 0.8",
}
PROFILE_OVERRIDES = {
    "binary_gcode": "0",
    "arc_fitting": "disabled",
    "fill_density": "100%",
    "fill_pattern": "rectilinear",
    "bottom_solid_layers": "3",
    "top_solid_layers": "3",
    "support_material": "0",
    "brim_width": "0",
    "skirt_height": "0",
    "skirts": "0",
    # Keep the nominal outline uniform rather than shrinking the first toolpath.
    "elefant_foot_compensation": "0",
}
PROFILE_REQUIRED = {"nozzle_diameter": "0.8", "printer_model": "MK4", "filament_type": "PLA",
                    "first_layer_height": "0.2", "layer_height": "0.4",
                    "use_relative_e_distances": "1"}
SOLID_ROLES = {"Solid infill", "Top solid infill"}
PRINT_ROLES = SOLID_ROLES | {"Perimeter", "External perimeter"}
EXPECTED_Z = (0.2, 0.6, 1.0)
EXPECTED_HEIGHT = (0.2, 0.4, 0.4)
BED_CENTER = (125, 105)
PATH_XY_TOL_MM = 0.12
MIN_PATH_COVERAGE = 0.99


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sampled_passband_acceptance(frequencies_hz, s):
    lo, hi = RF_BAND_HZ
    frequencies = np.asarray(frequencies_hz)
    require(frequencies.ndim == 1 and frequencies.size > 2 and np.isfinite(frequencies).all() and
            np.all(np.diff(frequencies) > 0) and s.shape == (frequencies.size, 2, 2) and np.isfinite(s).all(),
            "RF acceptance requires finite, ordered two-port samples")
    band = (frequencies >= lo - EDGE_SERIALIZATION_TOL_HZ) & (frequencies <= hi + EDGE_SERIALIZATION_TOL_HZ)
    f = frequencies[band]
    require(f.size > 2 and abs(f[0] - lo) <= EDGE_SERIALIZATION_TOL_HZ and
            abs(f[-1] - hi) <= EDGE_SERIALIZATION_TOL_HZ and float(np.diff(f).max()) <= 0.5e6,
            "RF samples must cover both passband edges with at most 0.5 MHz spacing")
    s21 = np.abs(s[band, 1, 0])
    s11 = np.abs(s[band, 0, 0])
    require(np.isfinite(s21).all() and np.isfinite(s11).all(), "S-parameter magnitudes must be finite")
    insertion_loss = -20 * np.log10(np.maximum(s21, 1e-300))
    return_loss = -20 * np.log10(np.maximum(s11, 1e-300))
    il_idx, rl_idx = int(insertion_loss.argmax()), int(return_loss.argmin())
    il_max, rl_min = float(insertion_loss[il_idx]), float(return_loss[rl_idx])
    # Compare the magnitude before log conversion so exact equality cannot round into a pass.
    il_pass = float(s21.min()) > 10 ** (-MAX_INSERTION_LOSS_DB / 20)
    rl_pass = float(s11.max()) < 10 ** (-MIN_RETURN_LOSS_DB / 20)
    return {"passband_hz": list(RF_BAND_HZ), "samples": int(f.size),
            "max_grid_spacing_hz": float(np.diff(f).max()),
            "insertion_loss_limit_db": MAX_INSERTION_LOSS_DB, "insertion_loss_operator": "<",
            "return_loss_limit_db": MIN_RETURN_LOSS_DB, "return_loss_operator": ">",
            "worst_insertion_loss_db": il_max, "worst_insertion_loss_hz": float(f[il_idx]),
            "worst_return_loss_db": rl_min, "worst_return_loss_hz": float(f[rl_idx]),
            "passes_insertion_loss": il_pass, "passes_return_loss": rl_pass,
            "passes_sampled_component_model": il_pass and rl_pass}


def sampled_rf_check(design):
    spec = hydra_pcb.studio_spec(points=RF_SWEEP_POINTS)
    f, s = engine_touchstone(spec, {"id": "hydra6-pla", "label": "Strict passband comparison", "design": design})
    return sampled_passband_acceptance(f, s)


def profile_config(bundle):
    profiles = ConfigParser(interpolation=None, delimiters=("=",), strict=False)
    with bundle.open(encoding="utf-8-sig") as source:
        profiles.read_file(source)

    def flatten(kind, name):
        profile = dict(profiles[f"{kind}:{name}"])
        values = {}
        for parent in profile.pop("inherits", "").split(";"):
            if parent.strip():
                values.update(flatten(kind, parent.strip()))
        values.update(profile)
        return values

    config = {}
    for kind, name in PROFILE_NAMES.items():
        config.update(flatten(kind, name))
    require(all(config.get(key) == value for key, value in PROFILE_REQUIRED.items()),
            "Vendor preset does not match the expected MK4 0.8 mm PLA profile")
    config.update(PROFILE_OVERRIDES)
    config["printer_settings_id"] = PROFILE_NAMES["printer"]
    config["print_settings_id"] = f"{PROFILE_NAMES['print']} - FIL-005 solid slab"
    config["filament_settings_id"] = PROFILE_NAMES["filament"]
    return config


def write_substrate(path, width, depth, thickness):
    points = [(0, 0, 0), (width, 0, 0), (width, depth, 0), (0, depth, 0),
              (0, 0, thickness), (width, 0, thickness), (width, depth, thickness), (0, depth, thickness)]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    write_3mf(path, points, faces, name="Hydra-6 PLA substrate", decimals=6,
              description="Flat dielectric slab. Board outline from the retained Hydra-6 PCB. Units: mm.")


def slicer_mesh_info(body, size):
    info = dict(re.findall(r"^([a-z_]+)\s*=\s*(.*?)\s*$", body, re.MULTILINE))
    require(info.get("manifold") == "yes" and info.get("number_of_parts") == "1",
            "Slicer needs to read back one manifold PLA part")
    actual = [float(info[f"size_{axis}"]) for axis in "xyz"]
    require(all(math.isclose(a, b, abs_tol=1e-4) for a, b in zip(actual, size, strict=True)),
            f"Slicer mesh dimensions differ from the PCB stackup: {actual}")
    require(math.isclose(float(info["volume"]), math.prod(size), abs_tol=0.02),
            "Slicer mesh volume differs from the full rectangular substrate")
    return {"parts": 1, "manifold": True, "size_mm": actual,
            "triangles": int(info["number_of_facets"]), "volume_mm3": float(info["volume"])}


def gcode_layers(body):
    """Read linear XY extrusions from PrusaSlicer ASCII output for this profile."""
    settings = dict(re.findall(r"^; (\w+) = ([^\r\n]+)$", body, re.MULTILINE))
    require(all(settings.get(key) == value for key, value in PROFILE_REQUIRED.items()),
            "The G-code configuration does not match the 0.8 mm MK4 PLA profile")
    require(settings.get("fill_density") == "100%" and settings.get("support_material") == "0",
            "The G-code configuration must specify solid fill and no supports")
    require(re.search(r"^M862\.1 P0\.8(?:\s|$)", body, re.MULTILINE), "Nozzle check missing from machine G-code")

    layers = []
    absolute_xy = relative_e = metric = False
    role = "Custom"
    width = x = y = z = None
    for line in body.splitlines():
        if line == ";LAYER_CHANGE":
            layers.append({"moves": []})
        elif line.startswith((";Z:", ";HEIGHT:")):
            key, value = line[1:].split(":", 1)
            layers[-1][key] = float(value)
        elif line.startswith(";TYPE:"):
            role = line.removeprefix(";TYPE:")
        elif line.startswith(";WIDTH:"):
            width = float(line.removeprefix(";WIDTH:"))

        code = line.partition(";")[0].split()
        if not code:
            continue
        command = code[0]
        if command in {"G90", "G91"}:
            absolute_xy = command == "G90"
        elif command in {"M82", "M83"}:
            relative_e = command == "M83"
        elif command in {"G20", "G21"}:
            metric = command == "G21"
        elif command in {"G0", "G1", "G2", "G3"} and layers:
            require(absolute_xy and relative_e and metric and command in {"G0", "G1"},
                    "Unsupported positioning, units, extrusion mode or arc in toolpaths")
            fields = {word[0]: float(word[1:]) for word in code[1:] if word[0] in "XYZE"}
            next_x, next_y, z = fields.get("X", x), fields.get("Y", y), fields.get("Z", z)
            if fields.get("E", 0) > 0 and (next_x, next_y) != (x, y) and role != "Custom":
                require(role in PRINT_ROLES, f"Unexpected extrusion role: {role}")
                require(None not in (x, y, next_x, next_y, z, width) and 0.6 <= width <= 1.2,
                        "Missing position or unexpected bead width in extrusion path")
                require(math.isclose(z, layers[-1]["Z"], abs_tol=1e-6),
                        "Extrusion Z does not match the stated layer")
                layers[-1]["moves"].append((role, (x, y), (next_x, next_y), width, fields["E"]))
            x, y = next_x, next_y

    require(tuple(layer.get("Z") for layer in layers) == EXPECTED_Z and
            tuple(layer.get("HEIGHT") for layer in layers) == EXPECTED_HEIGHT,
            "G-code layer schedule does not fill the 1.000 mm slab")
    return layers


def inspect_paths(body, width, depth):
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union

    cx, cy = BED_CENTER
    nominal = box(cx - width / 2, cy - depth / 2, cx + width / 2, cy + depth / 2)
    gate = nominal.buffer(PATH_XY_TOL_MM)
    result = []
    for layer in gcode_layers(body):
        moves = layer["moves"]
        roles = {role for role, *_ in moves}
        require("External perimeter" in roles and roles.intersection(SOLID_ROLES),
                f"Layer {layer['Z']} must contain an external perimeter and solid infill")
        swept = unary_union([LineString((start, end)).buffer(bead / 2)
                             for _, start, end, bead, _ in moves])
        require(gate.covers(swept) and all(abs(a - b) <= PATH_XY_TOL_MM
                                         for a, b in zip(nominal.bounds, swept.bounds, strict=True)),
                f"Extrusion leaves or truncates the declared board outline on layer {layer['Z']}")
        coverage = swept.intersection(nominal).area / nominal.area
        require(coverage >= MIN_PATH_COVERAGE, f"Insufficient modeled XY path coverage on layer {layer['Z']}")
        result.append({"z_mm": layer["Z"], "height_mm": layer["HEIGHT"],
                       "moves": len(moves), "roles": sorted(roles),
                       "filament_commanded_mm": round(sum(move[-1] for move in moves), 4),
                       "bead_width_mm": [min(move[-2] for move in moves), max(move[-2] for move in moves)],
                       "swept_bounds_on_bed_mm": list(swept.bounds), "modeled_xy_coverage": coverage})
    return result


def run_slicer(slicer, datadir, *args):
    process = subprocess.run([str(slicer), "--datadir", str(datadir), *map(str, args)],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    log = process.stdout + process.stderr
    require(process.returncode == 0, log.strip())
    return log


def check_back_copper(path, width, depth):
    from shapely.geometry import Polygon, box

    body = path.read_text(encoding="ascii")
    regions = cad.parse_gerber_regions(body)
    require(len(regions) == 1 and "%TF.FileFunction,Copper,L2,Bot*%" in body,
            "Expected one continuous bottom copper Gerber region")
    ox, oy = cad.KICAD_ORIGIN_MM
    nominal = box(ox, -oy - depth, ox + width, -oy)
    ground = Polygon(regions[0])
    require(ground.is_valid and ground.equals_exact(nominal, cad.GERBER_TOL_MM, normalize=True),
            "The ground region does not match the board outline")
    return len(regions)


def write_delivery_readme(path, rf):
    status = "PASS" if rf["passes_sampled_component_model"] else "FAIL"
    path.write_text(f"""# Hydra-6 PLA print and separate copper artwork

The 3MF is the flat PLA substrate in millimetres. The included G-code is for
an Original Prusa MK4 with a 0.8 mm nozzle and Prusament PLA. For another printer,
open the 3MF at 100% scale, lay it flat, and re-slice on that machine's own 0.8 mm
PLA profile. Use full solid fill and a layer schedule that totals 1.00 mm.
The included MK4 slice uses 0.20 + 0.40 + 0.40 mm layers.

The `copper/` directory contains the KiCad board, DXF and three registered
Gerber layers. Use the front layer for the patterned 60 µm copper, the back
layer for the continuous ground and Edge.Cuts for the final outline. Keep the
front pattern registered to the board at 1:1. The two feeds extend to the west
and east edges. The 0.100 mm minimum clearance is a copper-patterning dimension.
The printed substrate is continuous across every copper gap. Check the printed
thickness and flatness, final copper-to-dielectric stackup and both launches
before RF measurement. An adhesive layer can change the stackup.

`verification.json` and `slicer-log.txt` record local slicer and CAM checks.
The Touchstone file is the nominal component-model prediction. The owner
requires insertion loss <3 dB and input return loss >10 dB across
2.342048–2.542048 GHz. The sampled component model gives worst-case insertion
loss {rf['worst_insertion_loss_db']:.3f} dB and minimum input return loss
{rf['worst_return_loss_db']:.3f} dB. Sampled RF verdict **{status}**.
Fabrication and independently measured RF acceptance are pending.
""", encoding="utf-8")


def build(slicer, bundle, root):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    spec = hydra_pcb.studio_spec(points=RF_SWEEP_POINTS)
    candidate = studio.evaluate(spec, fixture["design"])
    rf = sampled_passband_acceptance(*engine_touchstone(spec, candidate))
    geometry = candidate["geometry"]
    width, depth = geometry["board"]["width_mm"], geometry["board"]["height_mm"]
    substrate = geometry["substrate"]
    require(geometry["units"] == "mm" and geometry["layout_feasible"] and candidate["feasible"] and
            substrate["id"] == "pla-1.0" and substrate["h_mm"] == EXPECTED_Z[-1],
            "Expected the recorded 1.000 mm PLA design to meet its development mask")
    copper = cad.audit_copper(geometry, f0_hz=hydra_pcb.CASE["f0_hz"])
    topology = cad.topology_check(geometry, f0_hz=hydra_pcb.CASE["f0_hz"])
    require(copper["passed"] and topology["isomorphic"] and topology["isomorphisms"] == 1,
            "Retained copper fails its topology or geometry check")

    delivery = root / "delivery"
    delivery.mkdir()
    config = profile_config(bundle)
    profile = delivery / "Prusa-MK4-0.8-PLA-hydra6.ini"
    profile.write_text("".join(f"{key} = {value}\n" for key, value in sorted(config.items())), encoding="utf-8")
    size = (width, depth, substrate["h_mm"])
    part = delivery / "hydra6-pla-substrate.3mf"
    gcode = delivery / "hydra6-pla-substrate-MK4-0.8.gcode"
    write_substrate(part, *size)
    datadir = root / "slicer-data"
    mesh_log = run_slicer(slicer, datadir, "--info", part)
    mesh = slicer_mesh_info(mesh_log, size)
    slice_log = run_slicer(slicer, datadir, "--load", profile, "--config-compatibility", "disable",
                          "--center", ",".join(map(str, BED_CENTER)), "--export-gcode", "--output", gcode, part)
    body = gcode.read_text(encoding="utf-8")
    layers = inspect_paths(body, width, depth)
    (delivery / "slicer-log.txt").write_text(mesh_log + "\n" + slice_log, encoding="utf-8")

    cad_dir = delivery / "copper"
    board_text = cad.kicad_pcb_text(spec, candidate)
    cad.read_kicad_pcb(board_text, spec)
    plot = cad.kicad_cli_check(spec, candidate, workdir=cad_dir, board_text=board_text)
    require(plot.get("loaded") and not plot["drc_unexpected"] and plot["drc_unconnected"] == 0 and
            plot["gerber_regions"] == plot["drawn_polygons"] > 0 and not plot["unmatched_regions"] and
            plot["board_error_mm"] <= cad.GERBER_TOL_MM,
            "KiCad did not reproduce the retained top copper and board outline")
    plot["bottom_ground_regions"] = check_back_copper(cad_dir / "gerber/hydra6-B_Cu.gbr", width, depth)
    plot.pop("workdir")
    (cad_dir / "hydra6.kicad_prl").unlink(missing_ok=True)
    dxf, _, _ = studio.export_candidate(spec, candidate, "dxf")
    (cad_dir / "hydra6-copper.dxf").write_bytes(dxf)
    touchstone, _, _ = studio.export_candidate(spec, candidate, "s2p")
    (delivery / "hydra6-component-model.s2p").write_bytes(touchstone)

    report = {
        "schema": "metaclaw.hydra6.pla-print-handoff/1",
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "source_design": FIXTURE.relative_to(REPO).as_posix(),
        "substrate": {"nominal_size_mm": list(size), "material_model": substrate, "mesh_readback": mesh},
        "slicer": {"gcode_header": body.splitlines()[0], "vendor_profile": PROFILE_NAMES,
                   "profile_overrides": PROFILE_OVERRIDES,
                   "nozzle_mm": 0.8, "modeled_xy_tolerance_mm": PATH_XY_TOL_MM,
                   "minimum_modeled_xy_coverage": MIN_PATH_COVERAGE, "layers": layers},
        "copper": {"nets": copper["nets"], "min_clearance_mm": copper["min_clearance_mm"],
                   "cross_couplings": hydra_pcb.PHYSICAL_CROSS_COUPLINGS,
                   "unmodeled_proximities": len(copper["unmodelled_proximities"]), "kicad": plot},
        "rf_component_model": {"development_margin_db": candidate["mask_margin_db"],
                               "development_mask": spec["mask"],
                               **cad.response_metrics(spec, candidate),
                               "strict_passband_acceptance": rf},
        "qualification": {"slice": "passed", "physical_print": "pending",
                          "manufactured_rf": "pending", "full_wave": "not run"},
    }
    (delivery / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_delivery_readme(delivery / "README.md", rf)
    return delivery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slicer", type=Path, help="PrusaSlicer console executable")
    parser.add_argument("--vendor-profile", type=Path, help="Defaults to the slicer's bundled PrusaResearch.ini")
    parser.add_argument("--output", type=Path, help="New directory for the handoff")
    parser.add_argument("--rf-check-only", action="store_true", help="Score the retained design without slicing")
    args = parser.parse_args()
    if args.rf_check_only:
        if any((args.slicer, args.vendor_profile, args.output)):
            parser.error("--rf-check-only runs by itself")
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        report = sampled_rf_check(fixture["design"])
        print(json.dumps(report, indent=2))
        return 0 if report["passes_sampled_component_model"] else 1
    if args.slicer is None or args.output is None:
        parser.error("--slicer and --output are required to build the handoff")
    slicer = args.slicer.resolve(strict=True)
    profile = args.vendor_profile or slicer.parent / "resources/profiles/PrusaResearch.ini"
    require(not args.output.exists(), f"Output directory already exists: {args.output}")
    scratch = REPO / "tmp"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="hydra6-print-", dir=scratch) as temp:
        delivery = build(slicer, profile, Path(temp))
        shutil.copytree(delivery, args.output)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
