"""Read-only model choices and explicit analytical board network construction.

No model is guessed for an unknown part. Field SBlocks are supplied by their
owner; this module neither finds a cache nor launches a solver.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from . import geom, region
from .blocks import land_policy, validate_seam
from .parts import parts
from .paths import channels
from .solvers.mock import line_params
from .stackup import C0, parse_value

SCHEMA = "metaclaw.board-models/1"
KINDS = {"line_estimate", "harp_planar", "harp_stack", "ideal_short", "ideal_rlc",
         "rlc_parasitic", "touchstone", "short", "open", "body_fixture", "pin_table",
         "circuit_link", "ports_only"}


def load_models(source=None):
    """Read models.json or a decoded object; never write or follow a model file."""
    if source is None:
        source = {"schema": SCHEMA, "defaults": {}, "blocks": {}}
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_symlink() or path.stat().st_size > 1024 * 1024:
            raise ValueError("models.json must be an unlinked file below 1 MiB")
        source = json.loads(path.read_text(encoding="utf-8"),
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    if not isinstance(source, dict) or source.get("schema", SCHEMA) != SCHEMA:
        raise ValueError("Unsupported models.json schema")
    if set(source) - {"schema", "defaults", "blocks", "frequencies_hz"}:
        raise ValueError("Unknown models.json fields")
    result = deepcopy(source)
    result.setdefault("schema", SCHEMA)
    result.setdefault("defaults", {})
    result.setdefault("blocks", {})
    if not isinstance(result["defaults"], dict) or not isinstance(result["blocks"], dict):
        raise ValueError("Model defaults and blocks must be objects")
    for key, value in result["defaults"].items():
        if key not in {"interconnect", "transition", "component2", "componentN", "rfic"} or value not in KINDS:
            raise ValueError("Unknown default model kind")
    for key, entry in result["blocks"].items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise ValueError("Model overrides need a block id or unique reference and an object")
        if set(entry) - {"model_kind", "value", "value_si", "kind", "series_ohms", "reference_plane", "sblock"}:
            raise ValueError(f"Unknown model override for {key}")
        if entry.get("model_kind") is not None and entry["model_kind"] not in KINDS:
            raise ValueError(f"Unknown model kind for {key}")
        for field in ("value_si", "series_ohms"):
            if field in entry and (type(entry[field]) not in (int, float) or
                                   not math.isfinite(entry[field]) or entry[field] < 0):
                raise ValueError(f"{key}.{field} must be finite and nonnegative")
        if "kind" in entry and entry["kind"] not in ("R", "L", "C"):
            raise ValueError(f"Invalid component kind for {key}")
    if "frequencies_hz" in result:
        frequency_grid(result["frequencies_hz"])
    return result


def frequency_grid(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not 1 <= len(values) <= 2001 or not np.isfinite(values).all() or \
            np.any(values <= 0) or np.any(np.diff(values) <= 0):
        raise ValueError("frequencies_hz must contain 1..2001 increasing positive finite samples")
    return values


def choice_for(block, choices, nominal=None):
    entry = dict(choices["blocks"].get(block.get("reference"), {}))
    entry.update(choices["blocks"].get(block["id"], {}))
    entry.setdefault("model_kind", choices["defaults"].get(block["type"]))
    if nominal:
        entry.setdefault("kind", nominal["kind"])
        entry.setdefault("value_si", nominal["value_si"])
        entry["value_source"] = "user_entry" if "value" in entry or "value_si" in choices["blocks"].get(
            block["id"], {}) or "value_si" in choices["blocks"].get(block.get("reference"), {}) else nominal["source"]
    if "value" in entry:
        value = parse_value(entry["value"], entry.get("kind"))
        if value is None:
            raise ValueError(f"Unsupported value for {block.get('reference', block['id'])}")
        entry["value_si"] = value
    return entry


def _series_s(impedance, z0=50.0):
    reflection = impedance / (2 * z0 + impedance)
    through = 2 * z0 / (2 * z0 + impedance)
    return np.array([[reflection, through], [through, reflection]]).transpose(2, 0, 1)


def component_block(block, choice, freqs, reference_nets):
    from .sblock import SBlock
    kind = choice.get("model_kind")
    if kind is None or kind == "ports_only":
        return None
    land = land_policy(kind, choice.get("reference_plane"))
    ports = [deepcopy(p) for p in block["ports"] if p["net"] not in reference_nets]
    if kind == "touchstone":
        supplied = choice.get("sblock")
        if supplied is None:
            raise ValueError("Touchstone model requires an explicitly loaded SBlock")
        result = SBlock.from_json(supplied)
        if [p["node"] for p in result.ports] != [p["node"] for p in ports]:
            raise ValueError("Touchstone port-to-seam map differs from component terminals")
        _match_ports(ports, result.ports)
        result.limitations.extend(land["limitations"])
        return result
    if kind not in ("ideal_rlc", "rlc_parasitic", "short", "ideal_short", "open"):
        raise ValueError(f"{kind} is not available before its later whole-board package")
    if len(ports) not in (1, 2):
        raise ValueError("Intrinsic two-terminal model needs one signal and ground, or two signal ports")
    for port in block["ports"]:
        for seam in port.get("seams", [port]):
            validate_seam(seam, seam)
    limitations = ["Nominal intrinsic circuit model; no package, tolerance, bias or temperature model"]
    source = {}
    if kind == "open":
        matrix = np.broadcast_to(np.eye(len(ports)), (len(freqs), len(ports), len(ports))).astype(complex).copy()
    else:
        value, part_kind = choice.get("value_si"), choice.get("kind")
        if kind in ("short", "ideal_short"):
            value, part_kind = 0., "R"
        if value is None or part_kind not in ("R", "L", "C"):
            return None
        if part_kind == "C" and value <= 0:
            raise ValueError("Capacitance must be positive; use the explicit open model for an open circuit")
        omega = 2 * np.pi * freqs
        impedance = np.full(len(freqs), complex(value)) if part_kind == "R" else \
            1j * omega * value if part_kind == "L" else 1 / (1j * omega * value)
        resistance = choice.get("series_ohms", 0.) if kind == "rlc_parasitic" else 0.
        impedance = impedance + resistance
        source["component"] = {"kind": part_kind, "value_si": value, "series_ohms": resistance,
                               "reference": block["reference"], "topology": "shunt" if len(ports) == 1 else "series"}
        matrix = _series_s(impedance) if len(ports) == 2 else ((impedance - 50) / (impedance + 50))[:, None, None]
    source["value_source"] = choice.get("value_source", "user_entry")
    return SBlock(block["id"], kind, freqs, matrix, ports, [50.] * len(ports),
                  "ideal" if kind in ("short", "ideal_short", "open") else
                  "user_entry" if source["value_source"] == "user_entry" else "analytic_estimate",
                  "Intrinsic lumped circuit element; not a field simulation", limitations, source)


def _match_ports(expected_ports, actual_ports):
    """Require the complete WB1 physical seam set, including merged pads."""
    from .sblock import validate_ports
    expected = validate_ports(expected_ports)
    actual = validate_ports(actual_ports)
    if set(expected) != set(actual):
        raise ValueError("Supplied SBlock must preserve every physical per-pad seam")
    for node in expected:
        if expected[node]["reference_conductor"] != actual[node]["reference_conductor"]:
            raise ValueError(f"Seam {node} reference mismatch: {expected[node]['reference_conductor']!r} "
                             f"versus {actual[node]['reference_conductor']!r}")
        validate_seam(expected[node], actual[node])


def line_estimate(board, channel, freqs):
    """Centreline transmission graph; collinear overlap uses the widest trace.

    Lands are equipotential and have no parasitics. The graph is noded before
    widths are assigned, so overlapping layout segments are never double-counted.
    Floating stubs remain open. Barrels/layer changes and fills are refused here.
    """
    from .network import assemble
    from .sblock import SBlock
    freqs = frequency_grid(freqs)
    ports = deepcopy(channel["ports"])
    references = {p["reference_conductor"] for p in ports}
    if len(references) != 1 or None in references:
        raise ValueError(f"Line estimate reference conductors differ or are unresolved: {sorted(map(str, references))}")
    if len({s["layer"] for s in channel["islands"]}) != 1 or any(m.startswith("via:") for m in channel["members"]):
        raise ValueError("Line estimate refuses a barrel/layer transition; use a whole-net stack model")
    if any(m.startswith("fill:") for m in channel["members"]):
        raise ValueError("Line estimate cannot represent a signal fill as a centreline")
    selected = [t for i, t in enumerate(board.tracks) if "track:" + (t.uuid or str(i)) in channel["members"]]
    raw = [(LineString(geom.track_points(t)), t.width, t.layer) for t in selected if geom.track_length(t) > 1e-9]
    if not raw:
        raise ValueError("Line estimate requires a nonzero track centreline")
    pad_shapes = {}
    for fp in board.footprints:
        for p in fp.pads:
            node = f"{fp.ref or fp.uuid}.{p.number}"
            if any(port["node"] == node for port in ports):
                pad_shapes[node] = geom.pad_polygon(fp, p)
    outside_lands = []
    lands = unary_union(list(pad_shapes.values()))
    for line, _, _ in raw:
        clipped = line.difference(lands)
        if not clipped.is_empty:
            outside_lands.append(clipped)
    combined = unary_union(outside_lands)
    lines = [combined] if combined.geom_type == "LineString" else list(combined.geoms)
    ref = next(iter(references))
    node_ports = {p["node"]: p for p in ports}

    def terminal(xy):
        matches = [node for node, shape in pad_shapes.items() if shape.buffer(1e-7).covers(Point(xy))]
        if len(matches) > 1:
            raise ValueError("Overlapping different pad terminals require an explicit junction model")
        if matches:
            return deepcopy(node_ports[matches[0]])
        node = channel["id"] + ":" + ",".join(f"{v:.8f}" for v in xy)
        return {"node": node, "net": channel["net"], "land_owner": channel["block_id"],
                "reference_conductor": ref}

    # Material rules are inherited from the selected-net analytical model.
    material = region.extract(board, channel["net"])
    primitives, sections = [], []
    for line in lines:
        coordinates = list(line.coords)
        for a, b in zip(coordinates, coordinates[1:]):
            segment = LineString([a, b])
            midpoint = segment.interpolate(0.5, normalized=True)
            hits = [(width, layer) for path, width, layer in raw if path.distance(midpoint) < 1e-8]
            width, layer = max(hits)
            pa, pb = terminal(a), terminal(b)
            if pa["node"] == pb["node"]:
                continue
            zc, eps, loss = line_params(material, layer, width)
            length = segment.length
            gl = 1j * 2 * np.pi * freqs * math.sqrt(eps) / C0 * (1 - 0.5j * loss) * length * 1e-3
            acoef, bcoef, ccoef = np.cosh(gl), zc * np.sinh(gl), np.sinh(gl) / zc
            denominator = 2 * acoef + bcoef / 50 + ccoef * 50
            reflection = (bcoef / 50 - ccoef * 50) / denominator
            through = 2 / denominator
            s = np.array([[reflection, through], [through, reflection]]).transpose(2, 0, 1)
            section = {"start_mm": list(a), "end_mm": list(b), "length_mm": length,
                       "width_mm": width, "layer": layer, "z0_ohms": zc, "eps_eff": eps, "tan_d": loss}
            sections.append(section)
            primitives.append(SBlock(f"line:{len(primitives)}", "line_estimate", freqs, s,
                                     [pa, pb], [50., 50.], "analytic_estimate",
                                     "Analytical transmission-line estimate; not a field simulation", [], {"section": section}))
    if not primitives:
        raise ValueError("All track centreline lies inside one ideal land")
    # Open interior stubs deliberately terminate at gamma=+1; they are not loads.
    counts = {}
    for primitive in primitives:
        for port in primitive.ports:
            counts[port["node"]] = counts.get(port["node"], 0) + 1
    external = [p["node"] for p in ports]
    if any(node not in counts for node in external):
        raise ValueError("Pad does not meet a track centreline; analytic attachment is ambiguous")
    stubs = {node: 1. + 0j for node, count in counts.items() if count == 1 and node not in external}
    result = assemble(primitives, external, terminations=stubs, board_freqs=freqs)
    result.id, result.model_kind = channel["id"], "line_estimate"
    result.ports = ports
    result.source = {"net": channel["net"], "sections": sections}
    result.engine_statement = "Analytical transmission-line graph; not a field simulation"
    result.limitations = ["Model estimate; not physically qualified", "Collinear overlaps use the maximum track width",
                          "Ideal equipotential lands; no connector, pad, bend or step parasitics",
                          "No inter-block coupling, copper loss, radiation or material dispersion"]
    return result


def build_network(board, inventory, path, choices, freqs):
    """Prepare SBlocks and exposed ends for both oracle and circuit handoff."""
    from .sblock import SBlock
    choices = load_models(choices)
    freqs = frequency_grid(freqs)
    if "frequencies_hz" in choices and not np.array_equal(freqs, choices["frequencies_hz"]):
        raise ValueError("Requested grid differs from the stored board frequency plan")
    indexed = {b["id"]: b for b in inventory["blocks"]}
    copper = {c["id"]: c for c in channels(inventory)}
    for key in choices["blocks"]:
        matches = [b for b in indexed.values() if b["id"] == key or b.get("reference") == key]
        if key in copper:
            matches.append(copper[key])
        if len(matches) != 1:
            raise ValueError(f"Model override {key!r} does not identify one board block")
    nominal = {p["id"]: p for p in parts(board)}
    result, missing, terminations = [], [], {}
    exposed = [path["start"], path["end"]]
    done = set()
    for step in path["steps"] + [{"type": "component2", "id": key} for key in path["shunts"]]:
        if step["id"] in done:
            continue
        done.add(step["id"])
        if step["type"] == "interconnect":
            channel = copper[step["id"]]
            block = indexed[channel["block_id"]]
            choice = choice_for(block, choices)
            choice.update(choices["blocks"].get(channel["id"], {}))
            if choice["model_kind"] == "line_estimate":
                result.append(line_estimate(board, channel, freqs))
            elif choice["model_kind"] in ("harp_planar", "harp_stack", "touchstone") and "sblock" in choice:
                supplied = SBlock.from_json(choice["sblock"])
                if [p["node"] for p in supplied.ports] != [p["node"] for p in channel["ports"]]:
                    raise ValueError("Field port-to-seam mapping differs from board channel")
                _match_ports(channel["ports"], supplied.ports)
                result.append(supplied)
            else:
                raise ValueError(f"No supported interconnect model for {channel['net']}; select line_estimate or supply a field block")
        else:
            block = indexed[step["id"]]
            choice = choice_for(block, choices, nominal.get(block.get("component_id")))
            model = component_block(block, choice, freqs, inventory["reference_nets"])
            if model is None:
                shunt = step["id"] in path["shunts"]
                missing.append({"reference": block["reference"], "id": block["id"],
                                "state": "unattached" if shunt else "series_unknown",
                                "reason": "No model; no open, short or load is assumed"})
                if not shunt:
                    exposed.extend(p["node"] for p in block["ports"])
                else:
                    terminations.update({p["node"]: 1. + 0j for p in block["ports"]
                                         if p["net"] not in inventory["reference_nets"]})
            else:
                result.append(model)
    return {"blocks": result, "exposed": list(dict.fromkeys(exposed)), "not_included": missing,
            "terminations": terminations,
            "label": "N-port up to " + ", ".join(m["reference"] for m in missing if m["state"] == "series_unknown")
                     if any(m["state"] == "series_unknown" for m in missing) else f"{path['start']} to {path['end']}"}
