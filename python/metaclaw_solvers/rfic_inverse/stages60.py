"""Staged ADO design for the physical60 amplifier: select, size/bias, place, route, check.

ADO edits one closed design record, stage by stage. Every candidate is compiled
by the same physical compiler as the historical seed (design60) and must pass
the check stage before any numerical evaluation is spent on it. Check failures
go back to the model as stage-attributed repair feedback.

Passing these checks is construction evidence only. The screens are not
official DRC/LVS; `execute_official_checks` runs the PDK decks separately, and
Maxwell extraction and RF qualification remain separate evidence layers.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path

from metaclaw_core import yaml_io
from .design60 import (CAP_CELLS, DEFAULT_PLAN, NODE_NETS, SEARCH_SPACE,
                       compile_local_access_candidate60, _identity)

STAGES = ("select", "size_bias", "place", "route", "check")
EDIT_STAGES = STAGES[:4]
PROPOSAL_SCHEMA = "metahz.rfic-staged-proposal/1"
CHECK_SCHEMA = "metahz.rfic-staged-check/1"
FAMILY_ID = "ce-nx10-staged-ado-v1"
TOPOLOGIES = {"ce_rstab_bypass": "Common-emitter npn13G2 Nx10 with RSTAB/CBYP base bias and CIN/COUT coupling"}
CAP_OPTIONS = {"rfcmim_7um": "CQ1", "rfcmim_8p2um": "C13"}
LAYERS = {"TopMetal2": 134, "TopMetal1": 126}
# Pinned IHP SG13G2 minimum width (a) and spacing (b) from sg13g2_tech.json.
RULES_UM = {8: (.16, .18), 10: (.2, .21), 30: (.2, .21), 50: (.2, .21), 67: (.2, .21),
            126: (1.64, 1.64), 134: (2., 2.)}
DEVICE_CLEARANCE_UM = 1.
_RESERVED_IDS = {"staged60_unique", "staged60_seed"}


def _number(stage, identity, minimum, maximum, step, initial, unit, note):
    return dict(stage=stage, id=identity, kind="number", unit=unit, minimum=float(minimum),
                maximum=float(maximum), step=float(step), initial=float(initial), note=note)


def _choice(stage, identity, options, initial, note):
    return dict(stage=stage, id=identity, kind="choice", options=list(options), initial=initial, note=note)


def _offsets(device, note, axes=("dx", "dy")):
    return [_number("place", f"{device}_{axis}_um", -10, 10, 5, 0, "um", note) for axis in axes]


GRAMMAR = [
    _choice("select", "topology", TOPOLOGIES, "ce_rstab_bypass",
            "The only admitted topology; another needs its own LVS intent and device library"),
    _choice("select", "input_cap_cell", CAP_OPTIONS, "rfcmim_7um", "CIN input coupling capacitor PDK cell"),
    _choice("select", "bypass_cap_cell", CAP_OPTIONS, "rfcmim_8p2um", "CBYP base bypass capacitor PDK cell"),
    _choice("select", "output_cap_cell", CAP_OPTIONS, "rfcmim_8p2um", "COUT output coupling capacitor PDK cell"),
    _number("size_bias", "input_line_width_um", 2, 4, .5, 2, "um", "Input matching line width"),
    _number("size_bias", "output_line_width_um", 2, 4, .5, 2, "um", "Output matching line width"),
    _number("size_bias", "collector_supply_V", 1.2, 1.5, .05, 1.2, "V", "VCC supply"),
    _number("size_bias", "base_bias_supply_V", 1.05, 1.15, .01, 1.05, "V", "VBIAS supply through RSTAB"),
    *_offsets("q1", "Transistor offset"),
    *_offsets("rstab", "Stabilization resistor offset"),
    *_offsets("cbyp", "Bypass capacitor offset"),
    *_offsets("tap", "Substrate tap offset"),
    *_offsets("cin", "Input capacitor offset along the RF_IN pad row", ("dx",)),
    *_offsets("cout", "Output capacitor offset along the RF_OUT pad row", ("dx",)),
    _choice("place", "io_mirror", [False, True], False, "When true, cout_dx_um must equal -cin_dx_um"),
    _number("route", "input_meander_height_um", 20, 40, 5, 30, "um", "Input matching meander height"),
    _number("route", "output_meander_height_um", 20, 40, 5, 30, "um", "Output matching meander height"),
    _choice("route", "match_layer", LAYERS, "TopMetal2", "Layer of both matching lines"),
    _number("route", "bias_feed_width_um", 2, 4, 1, 3, "um", "Base and collector bias feed width"),
]
_BY_ID = {item["id"]: item for item in GRAMMAR}
_ANCHORED = {"q1": "Q1", "rstab": "RSTAB", "cbyp": "CBYP", "tap": "TAP", "cin": "CIN", "cout": "COUT"}


def default_design():
    return {item["id"]: item["initial"] for item in GRAMMAR}


def grammar_by_stage():
    """Model-facing grammar, grouped in stage order; check has no editable values."""
    stages = {stage: [{k: v for k, v in item.items() if k != "stage"} for item in GRAMMAR if item["stage"] == stage]
              for stage in EDIT_STAGES}
    stages["check"] = dict(automatic=True, screens=["construction opens and shorts", "layer width and spacing",
                           "device clearance", "routes over unrelated devices", "LVS connectivity intent"],
                           official_drc_lvs="separate configured native stage")
    return stages


def _legal(item, value):
    if item["kind"] == "choice":
        if type(value) is not type(item["initial"]) or value not in item["options"]:
            raise ValueError(f"{item['id']} must be one of {item['options']}")
        return value
    if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{item['id']} must be a finite number")
    tick = (value - item["minimum"]) / item["step"]
    if not item["minimum"] - 1e-9 <= value <= item["maximum"] + 1e-9 or not math.isclose(tick, round(tick), abs_tol=1e-6):
        raise ValueError(f"{item['id']} must lie on {item['minimum']}..{item['maximum']} in steps of {item['step']}")
    return round(item["minimum"] + round(tick) * item["step"], 9)


def validate_design(design):
    if not isinstance(design, dict) or set(design) != set(_BY_ID):
        raise ValueError("Staged design requires exactly the listed stage parameters")
    result = {key: _legal(_BY_ID[key], design[key]) for key in _BY_ID}
    if result["io_mirror"] and result["cout_dx_um"] != -result["cin_dx_um"]:
        raise ValueError("place: io_mirror requires cout_dx_um == -cin_dx_um")
    return result


def design_to_plan(design):
    """Split a design into the matching parameters and the compiler layout plan."""
    design = validate_design(design)
    parameters = {p["id"]: design[p["id"]] for p in SEARCH_SPACE}
    plan = deepcopy(DEFAULT_PLAN)
    plan["cells"] = dict(CIN=CAP_OPTIONS[design["input_cap_cell"]], CBYP=CAP_OPTIONS[design["bypass_cap_cell"]],
                         COUT=CAP_OPTIONS[design["output_cap_cell"]])
    for prefix, device in _ANCHORED.items():
        x, y = plan["anchors"][device]
        plan["anchors"][device] = [x + design[f"{prefix}_dx_um"], y + design.get(f"{prefix}_dy_um", 0.)]
    plan["match_layer"] = LAYERS[design["match_layer"]]
    plan["bias_feed_width_um"] = design["bias_feed_width_um"]
    plan["bias"] = dict(collector_supply_V=design["collector_supply_V"],
                        base_bias_supply_V=design["base_bias_supply_V"])
    return parameters, plan


def proposal_schema(parent_id):
    return {"type": "object", "additionalProperties": False,
            "required": ["schema", "parent_candidate_id", "hypothesis", "edits"], "properties": {
                "schema": {"const": PROPOSAL_SCHEMA}, "parent_candidate_id": {"const": parent_id},
                "hypothesis": {"type": "string", "maxLength": 500},
                "edits": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
                    "type": "object", "additionalProperties": False,
                    "required": ["stage", "parameter_id", "value"], "properties": {
                        "stage": {"enum": list(EDIT_STAGES)},
                        "parameter_id": {"enum": [item["id"] for item in GRAMMAR]},
                        "value": {"type": ["number", "string", "boolean"]}}}}}}


def validate_proposal(proposal, *, parent_id, current_design):
    """Apply a closed stage-tagged proposal to its parent's design."""
    if not isinstance(proposal, dict) or set(proposal) != {"schema", "parent_candidate_id", "hypothesis", "edits"}:
        raise ValueError("Staged proposal requires schema, parent_candidate_id, hypothesis and edits")
    if proposal["schema"] != PROPOSAL_SCHEMA or proposal["parent_candidate_id"] != parent_id:
        raise ValueError("Proposal schema or parent is stale")
    if not isinstance(proposal["hypothesis"], str) or not 1 <= len(proposal["hypothesis"]) <= 500:
        raise ValueError("Bounded design hypothesis required")
    edits = proposal["edits"]
    if not isinstance(edits, list) or not 1 <= len(edits) <= 8:
        raise ValueError("One to eight stage edits required")
    design = validate_design(current_design)
    seen = set()
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"stage", "parameter_id", "value"}:
            raise ValueError("Each edit requires exactly stage, parameter_id and value")
        item = _BY_ID.get(edit["parameter_id"])
        if item is None or edit["parameter_id"] in seen:
            raise ValueError(f"Unknown or repeated parameter: {edit['parameter_id']}")
        if item["stage"] != edit["stage"]:
            raise ValueError(f"{edit['parameter_id']} belongs to stage {item['stage']}, not {edit['stage']}")
        seen.add(edit["parameter_id"])
        design[edit["parameter_id"]] = _legal(item, edit["value"])
    design = validate_design(design)
    if design == validate_design(current_design):
        raise ValueError("Proposal changes nothing; propose a fresh legal edit")
    return design


def compile_staged60(design, *, candidate_id, parent_candidate_id=None, lineage=None):
    """Compile a staged design through the unchanged physical60 compiler chain."""
    design = validate_design(design)
    _identity(candidate_id, "candidate_id")
    if candidate_id in _RESERVED_IDS:
        raise ValueError("Reserved compiler stage identity")
    parameters, plan = design_to_plan(design)
    scene = compile_local_access_candidate60(parameters, candidate_id=candidate_id,
        source_candidate_id="staged60_unique", original_candidate_id="staged60_seed", plan=plan)
    scene["parent_candidate_id"] = parent_candidate_id
    scene["family_id"] = FAMILY_ID
    scene["staged_design"] = deepcopy(design)
    scene["lineage"] = dict(kind="staged_ado_design", geometry_changed=True, evidence_inherited=False,
                            **deepcopy(lineage or {}))
    return scene


def _box(points):
    xs = [p[0] for p in points]; ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _gap(a, b):
    """Edge-to-edge distance of two boxes; negative means positive-area overlap."""
    dx = max(a[0] - b[2], b[0] - a[2]); dy = max(a[1] - b[3], b[1] - a[3])
    if dx < 0 and dy < 0:
        return max(dx, dy)
    return math.hypot(max(dx, 0.), max(dy, 0.))


def _layer_number(layer_id):
    _, number, datatype = layer_id.split(":")
    return int(number) if datatype == "0" else None


def _em_rectangles(scene):
    return [(_layer_number(b["layer_id"]), b["net_id"], b["object_id"], _box(b["outer_um"]))
            for b in scene["numerical_geometry"]["conductors"]]


def rule_screen(scene):
    """Minimum width and different-net spacing of the routed conductors."""
    violations = []
    rows = [r for r in _em_rectangles(scene) if r[0] in RULES_UM]
    for layer, net, identity, box in rows:
        width = min(box[2] - box[0], box[3] - box[1])
        if width < RULES_UM[layer][0] - 1e-9:
            violations.append(dict(check="min_width", stages=["size_bias", "route"],
                message=f"{identity} on layer {layer} is {width:.3f} um wide (< {RULES_UM[layer][0]} um)"))
    for i, (layer, net, identity, box) in enumerate(rows):
        for other_layer, other_net, other, other_box in rows[:i]:
            if layer != other_layer or net == other_net:
                continue
            gap = _gap(box, other_box)
            if 0 <= gap < RULES_UM[layer][1] - 1e-9:
                violations.append(dict(check="spacing", stages=["place", "route"],
                    message=f"{identity} ({net}) is {gap:.3f} um from {other} ({other_net}) on layer {layer}"
                            f" (< {RULES_UM[layer][1]} um)"))
    return violations


def _device_shapes(scene):
    roles = {layer["id"]: layer.get("role") for layer in scene["layout"]["layers"]}
    devices = {}
    for shape in scene["layout"]["flattened_shapes"]:
        if shape["ownership"] == "compact_device" and roles.get(shape["layer_id"]) in ("conductor", "via", "device_region"):
            devices.setdefault(shape["instance_id"], []).append(shape)
    return devices


def clearance_screen(scene):
    """Placed compact devices keep a minimum edge-to-edge clearance."""
    boxes = {k: _box([p for s in v for p in s["outer_um"]]) for k, v in _device_shapes(scene).items()}
    names = sorted(boxes)
    violations = []
    for i, a in enumerate(names):
        for b in names[:i]:
            gap = _gap(boxes[a], boxes[b])
            if gap < DEVICE_CLEARANCE_UM:
                violations.append(dict(check="device_clearance", stages=["place"],
                    message=f"{a} and {b} are {gap:.3f} um apart (< {DEVICE_CLEARANCE_UM} um)"))
    return violations


def crossing_screen(scene):
    """A route may touch a device's own metal only through one of its contacts."""
    pins = {}
    for pin in scene["layout"]["physical_pins"]:
        net = NODE_NETS.get(pin["node"])
        if net is not None:
            pins.setdefault((pin["device_id"], pin["layer"]), []).append((net, _box(pin["polygon_um"])))
    violations = []
    rows = [r for r in _em_rectangles(scene) if r[0] in RULES_UM]
    for device, shapes in _device_shapes(scene).items():
        for shape in shapes:
            layer = _layer_number(shape["layer_id"])
            if layer not in RULES_UM:
                continue
            box = _box(shape["outer_um"])
            for em_layer, net, identity, em_box in rows:
                if em_layer != layer or _gap(box, em_box) >= RULES_UM[layer][1] - 1e-9:
                    continue
                if any(n == net and _gap(p, em_box) <= 1e-9 for n, p in pins.get((device, layer), [])):
                    continue
                violations.append(dict(check="route_over_device", stages=["place", "route"],
                    message=f"{identity} ({net}) reaches {device} metal on layer {layer} without its {net} contact"))
                break
    return violations


def connectivity_intent(scene):
    """Strict LVS intent for the staged topology; never an executable RF/DC model."""
    devices = {d["id"]: d for d in scene["partition"]["devices"]}
    if scene.get("staged_design", {}).get("topology") != "ce_rstab_bypass" or set(devices) != {
            "Q1", "CIN", "CBYP", "COUT", "RSTAB", "TAP"}:
        raise ValueError("LVS intent requires the admitted ce_rstab_bypass device set")

    def cap(identity):
        p = devices[identity]["parameters"]
        return f"w={p['w_m']*1e6:g}u l={p['l_m']*1e6:g}u wfeed={p['wfeed_m']*1e6:g}u"
    return f'''* Staged physical60 ADO candidate {scene["candidate_id"]}; connectivity-only, never simulate.
* PDK extraction uses global-axis emitter dimensions and continuous pwell VSS.
.subckt rfic60 RF_IN RF_OUT VBIAS VCC VSS
Q1 VCC B VSS VSS npn13G2 Nx=10 we=900n le=70n m=1
CCIN RF_IN VBIAS VSS rfcmim {cap("CIN")} m=1
CCBYP B VBIAS VSS rfcmim {cap("CBYP")} m=1
CCOUT VCC RF_OUT VSS rfcmim {cap("COUT")} m=1
RRSTAB B VBIAS VSS rhigh w=.5u l=1.72u b=0 ps=0 m=1
RTAP VSS VSS ptap1 w=2u l=2u A=4p P=8u
.ends rfic60
'''


def _compile_failure(message):
    lowered = message.lower()
    if "short" in lowered:
        return dict(check="construction_short", stages=["place", "route"], message=message)
    if "open" in lowered:
        return dict(check="construction_open", stages=["route"], message=message)
    if "envelope" in lowered or "aperture" in lowered or "sheet" in lowered or "terminal" in lowered:
        return dict(check="placement_contact", stages=["place"], message=message)
    return dict(check="compile", stages=["select", "size_bias", "place", "route"], message=message)


def compile_and_check(design, *, candidate_id, parent_candidate_id=None, lineage=None):
    """Compile, then run every screen; returns (scene or None, check record)."""
    design = validate_design(design)
    violations, scene = [], None
    try:
        scene = compile_staged60(design, candidate_id=candidate_id,
                                 parent_candidate_id=parent_candidate_id, lineage=lineage)
    except ValueError as exc:
        violations.append(_compile_failure(str(exc)))
    if scene is not None:
        violations += rule_screen(scene) + clearance_screen(scene) + crossing_screen(scene)
        try:
            connectivity_intent(scene)
        except ValueError as exc:
            violations.append(dict(check="lvs_intent", stages=["select"], message=str(exc)))
    record = dict(schema=CHECK_SCHEMA, candidate_id=candidate_id, design=deepcopy(design),
                  status="passed" if not violations else "failed", violations=violations,
                  screens=["construction", "min_width", "spacing", "device_clearance",
                           "route_over_device", "lvs_intent"],
                  official_drc=False, official_lvs=False, physical_rf_qualified=False)
    return (scene if not violations else None), record


def repair_feedback(check, *, limit=6):
    """One line per violation, naming the stage the model should repair."""
    lines = [f"[{'/'.join(v['stages'])}] {v['check']}: {v['message']}" for v in check["violations"][:limit]]
    more = len(check["violations"]) - limit
    if more > 0:
        lines.append(f"... and {more} more check violations")
    return "Check stage failed for " + check["candidate_id"] + ": " + "; ".join(lines)


def execute_official_checks(scene, root, *, ledger, pdk_root, executable, timeout_seconds):
    """Run the official PDK DRC and strict LVS for one staged candidate.

    The caller owns the finite ledger. A candidate never borrows its parent's
    native checks; no RF solver or model is invoked.
    """
    from .design60 import export_gds60
    from .pdk_checks import run
    if (type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 300
            or timeout_seconds > ledger.allocation["per_job_seconds"]):
        raise ValueError("Explicit bounded native check timeout required")
    if ledger.snapshot()["remaining_seconds"] < 2 * timeout_seconds:
        raise ValueError("Both native checks must fit the existing finite allocation")
    root = Path(root).resolve(); root.mkdir(parents=True, exist_ok=False)
    yaml_io.write_yaml(root / "candidate.yaml", scene, overwrite=False)
    export_gds60(scene, root / "layout.gds")
    (root / "intended-lvs.cir").write_text(connectivity_intent(scene), encoding="ascii")
    results = {}
    for mode in ("drc", "lvs"):
        results[mode] = run(mode, root / "layout.gds", "rfic60", root / mode, ledger=ledger, pdk_root=pdk_root,
                            executable=executable, schematic=root / "intended-lvs.cir" if mode == "lvs" else None,
                            timeout=timeout_seconds)
    record = dict(schema="metahz.rfic-staged-official-check/1", candidate_id=scene["candidate_id"],
                  recorded_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  drc_passed=results["drc"].get("passed") is True, lvs_passed=results["lvs"].get("passed") is True,
                  parent_proof_inherited=False, physical_rf_qualified=False)
    yaml_io.write_yaml(root / "official-checks.yaml", record, overwrite=False)
    return record
