"""Deterministic new 60 GHz physical CE seed, without claimed RF results.

Only unchanged PDK device cells are reused from the retained source-generated
cell library. Placement, matching, bias feeds and returns are a new design.
All matching line sections are physical lossy conductors; there is no ideal
matching inductor or invisible bias tee in the intended die network.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
from pathlib import Path
import re

from metaclaw_core import yaml_io
from .technology60 import technology_manifest

REVISION = "ihp-sg13g2-60ghz-physical-compiler-v1"
UNIQUE_ID_REVISION = "ihp-sg13g2-60ghz-physical-compiler-v2"
LOCAL_ACCESS_REVISION = "ihp-sg13g2-60ghz-local-access-v1"
STUDY_ID = "ihp_sg13g2_60ghz_sft_pngf_v1"
FAMILY_ID = "ce-nx10-rfcmim-rhigh-topmetal2-v1"
ASSET = Path(__file__).with_name("assets") / "seed-layout.yaml"
ENVELOPE_UM = [0., 0., 240., 180.]
SEARCH_SPACE = [
    dict(id="input_meander_height_um", object_id="INPUT_MATCH",kind="length",unit="um",minimum=20., maximum=40., step=5., initial=30.),
    dict(id="output_meander_height_um", object_id="OUTPUT_MATCH",kind="length",unit="um",minimum=20., maximum=40., step=5., initial=30.),
    dict(id="input_line_width_um", object_id="INPUT_MATCH",kind="width",unit="um",minimum=2., maximum=4., step=.5, initial=2.),
    dict(id="output_line_width_um", object_id="OUTPUT_MATCH",kind="width",unit="um",minimum=2., maximum=4., step=.5, initial=2.),
]

# Reviewed PDK capacitor cells in the retained device library: source anchor
# and the unchanged PCell parameters that generated each geometry.
CAP_CELLS = {
    "CQ1": dict(source_anchor=[-88.5,-43.5], parameters={"w_m":7e-6,"l_m":7e-6,"wfeed_m":3e-6}),
    "C13": dict(source_anchor=[-67.9,-42.9], parameters={"w_m":8.2e-6,"l_m":8.2e-6,"wfeed_m":3e-6}),
}
# Layout plan for the staged ADO compiler. These defaults are the historical
# deterministic seed; compile_candidate60(plan=None) is unchanged by them.
DEFAULT_PLAN = dict(
    cells=dict(CIN="CQ1", CBYP="C13", COUT="C13"),
    anchors=dict(Q1=[140.,85.], CIN=[40.,80.], CBYP=[90.,95.], COUT=[190.,85.],
                 RSTAB=[110.,55.], TAP=[145.,45.]),
    match_layer=134, bias_feed_width_um=3.,
    bias=dict(collector_supply_V=1.2, base_bias_supply_V=1.05))


# Physical net reached by each compact-device contact node.
NODE_NETS = {"B":"BASE","C":"COLLECTOR","E":"RETURN","CIN_P":"INPUT","CIN_N":"MATCH","CIN_T":"RETURN",
             "CBYP_P":"BASE","CBYP_N":"MATCH","CBYP_T":"RETURN","COUT_P":"COLLECTOR","COUT_N":"OUTPUT",
             "COUT_T":"RETURN","RSTAB_P":"BASE","RSTAB_N":"MATCH","TAP":"RETURN"}


def validate_plan(plan):
    """Closed layout plan; geometry legality is left to the physical checks."""
    if not isinstance(plan, dict) or set(plan) != set(DEFAULT_PLAN):
        raise ValueError("Layout plan requires exactly " + ", ".join(sorted(DEFAULT_PLAN)))
    if not isinstance(plan["cells"], dict) or set(plan["cells"]) != set(DEFAULT_PLAN["cells"]) \
            or any(v not in CAP_CELLS for v in plan["cells"].values()):
        raise ValueError("Capacitor roles must use reviewed library cells")
    anchors = plan["anchors"]
    if not isinstance(anchors, dict) or set(anchors) != set(DEFAULT_PLAN["anchors"]):
        raise ValueError("Every device needs one placement anchor")
    for point in anchors.values():
        if (not isinstance(point, list) or len(point) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
            raise ValueError("Placement anchors must be finite 2D points")
    if plan["match_layer"] not in (126, 134):
        raise ValueError("Matching lines use TopMetal1 or TopMetal2 only")
    width = plan["bias_feed_width_um"]
    if type(width) not in (int, float) or not 2. <= width <= 4.:
        raise ValueError("Bias feed width outside the admitted 2-4 um range")
    bias = plan["bias"]
    if not isinstance(bias, dict) or set(bias) != {"collector_supply_V", "base_bias_supply_V"}:
        raise ValueError("Plan bias requires collector and base supplies")
    if not 1.2 <= bias["collector_supply_V"] <= 1.5 or not 1.05 <= bias["base_bias_supply_V"] <= 1.15:
        raise ValueError("Supplies outside the admitted campaign analysis range")
    return deepcopy(plan)


@lru_cache(maxsize=1)
def _library():
    library = yaml_io.read_yaml(ASSET)
    if library["source"]["revision_id"] != "ihp-sg13g2-access-child-20260921-v1":
        raise ValueError("Reviewed PDK device-cell source revision differs")
    return library


def validate_parameters(parameters=None):
    parameters = {} if parameters is None else parameters
    if not isinstance(parameters, dict) or set(parameters) - {p["id"] for p in SEARCH_SPACE}:
        raise ValueError("Only the closed physical matching dimensions are editable")
    result = {}
    for bound in SEARCH_SPACE:
        value = parameters.get(bound["id"], bound["initial"])
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Physical matching dimensions must be finite numbers")
        tick = (value - bound["minimum"]) / bound["step"]
        if not bound["minimum"] <= value <= bound["maximum"] or not math.isclose(tick, round(tick), abs_tol=1e-9):
            raise ValueError("Physical matching dimension is outside its frozen catalogue")
        result[bound["id"]] = float(value)
    return result


def _identity(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]{0,95}", value):
        raise ValueError(name + " must be a bounded safe identity")
    return value


def _bounds(shapes):
    points = [point for shape in shapes for point in shape["outer_um"]]
    return [min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points)]


def _translate(point, delta):
    return [round(point[i] + delta[i], 9) for i in range(2)]


def _rectangle(identifier, layer, net, a, b, width):
    if a == b or (a[0] != b[0] and a[1] != b[1]):
        raise ValueError("Physical routes require nonempty Manhattan segments")
    if a[1] == b[1]:
        x0, x1 = sorted((a[0], b[0])); y0, y1 = a[1]-width/2, a[1]+width/2
    else:
        y0, y1 = sorted((a[1], b[1])); x0, x1 = a[0]-width/2, a[0]+width/2
    return dict(id=identifier, source_object_id=identifier, source_kind="boundary",
                layer_id=f"gds:{layer}:0", outer_um=[[round(x, 9), round(y, 9)] for x, y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))],
                holes_um=[], net_id=net, instance_id=None, cell_path="rfic60",
                ownership="em", physical_representation="new_pdk_layout", passive_em="not_extracted",
                route_start_um=list(a), route_stop_um=list(b), route_width_um=width)


def compile_candidate60(parameters=None, *, candidate_id="seed60", parent_candidate_id=None, lineage=None,
                        plan=None):
    """Compile actual source geometry. This never marks physical checks passed.

    plan=None is the historical seed. A staged ADO plan moves devices, swaps
    reviewed capacitor cells, the matching layer, bias feed width and supplies;
    routes follow the device pins, and only the physical checks admit them.
    """
    parameters = validate_parameters(parameters)
    plan = validate_plan(DEFAULT_PLAN if plan is None else plan)
    anchor = {k: list(map(float, v)) for k, v in plan["anchors"].items()}
    _identity(candidate_id, "candidate_id")
    if parent_candidate_id is not None:
        _identity(parent_candidate_id, "parent_candidate_id")
        if parent_candidate_id == candidate_id:
            raise ValueError("A changed candidate requires a new identity")
    if lineage is not None and not isinstance(lineage, dict):
        raise ValueError("lineage must be explicit structured data")
    library = _library()
    technology = technology_manifest()
    shapes, pins, instances, labels = [], [], [], []
    devices = []

    def place(source_id, identifier, source_anchor, anchor, model, model_parameters, nodes):
        old = next(i for i in library["instances"] if i["circuit_instance_id"] == source_id)
        delta = [anchor[i]-source_anchor[i] for i in range(2)]
        emitted = []
        for original in library["flattened_shapes"]:
            if original.get("instance_id") != old["id"]:
                continue
            shape = deepcopy(original)
            shape.update(id=identifier+"/"+original["id"].split("/")[-1], instance_id=identifier,
                         cell_path="rfic60/"+identifier, ownership="compact_device", net_id=None,
                         source_object_id=original["id"])
            shape["outer_um"] = [_translate(p, delta) for p in shape["outer_um"]]
            shape["holes_um"] = [[_translate(p, delta) for p in ring] for ring in shape["holes_um"]]
            shapes.append(shape); emitted.append(shape["id"])
        for original in library["physical_pins"]:
            if original["device_id"] != source_id:
                continue
            pin = deepcopy(original)
            terminal = pin["terminal"]
            pin.update(id=identifier+"."+terminal, device_id=identifier, node=nodes[terminal])
            pin["polygon_um"] = [_translate(p, delta) for p in pin["polygon_um"]]
            pin["center_um"] = _translate(pin["center_um"], delta)
            pin["bounds_um"] = _translate(pin["bounds_um"][:2],delta)+_translate(pin["bounds_um"][2:],delta)
            pins.append(pin)
        for original in library["labels"]:
            if original["cell_path"] != old["cell_path"]:
                continue
            label = deepcopy(original)
            label.update(id=identifier+"/"+original["id"].split("/")[-1],cell_path="rfic60/"+identifier,
                         origin_um=_translate(original["origin_um"],delta))
            labels.append(label)
        instances.append(dict(id=identifier, circuit_instance_id=identifier, cell_id=old["cell_id"],
                              cell_path="rfic60/"+identifier, anchor_um=list(anchor),
                              source_instance=old["id"], correspondence="source_geometry_only"))
        devices.append(dict(id=identifier, model=model, parameters=model_parameters, terminals=nodes,
                            object_ids=emitted, ownership="unchanged_pdk_compact",
                            fields_in_interior=False, boundary_status="pending_independent_qualification"))

    def cap(role, nodes):
        cell = CAP_CELLS[plan["cells"][role]]
        place(plan["cells"][role], role, cell["source_anchor"], anchor[role], "cap_rfcmim",
              deepcopy(cell["parameters"]), nodes)

    place("npn13G3","Q1",[-42.2,-42.625],anchor["Q1"],"npn13G2",{"Nx":10,"selft":1,"Ny":1},
          {"C":"C","B":"B","E":"E","BN":"BN"})
    cap("CIN",{"PLUS":"CIN_P","MINUS":"CIN_N","TIE":"CIN_T"})
    cap("CBYP",{"PLUS":"CBYP_P","MINUS":"CBYP_N","TIE":"CBYP_T"})
    cap("COUT",{"PLUS":"COUT_P","MINUS":"COUT_N","TIE":"COUT_T"})
    place("R1","RSTAB",[-61.75,-54.14],anchor["RSTAB"],"rhigh",{"w_m":.5e-6,"l_m":1.72e-6,"b":0},
          {"PLUS0":"RSTAB_P","MINUS0":"RSTAB_N","BN":"BN"})
    place("SUB_TAP","TAP",[-48.,-57.],anchor["TAP"],"ptap1",{"w_m":2e-6,"l_m":2e-6},
          {"TIE":"TAP","SUB":"BN"})
    by_pin = {p["node"]:p for p in pins}
    contacts = {}

    def cut(node, side):
        pin = by_pin[node]; x0,y0,x1,y1 = pin["bounds_um"]; x,y = pin["center_um"]
        if side == "left": x=x0
        elif side == "right": x=x1
        elif side == "bottom": y=y0
        elif side == "top": y=y1
        else: raise ValueError("Unknown contact face")
        # Source E pin center is a half-grid midpoint; choose an interior grid
        # point without changing either edge or the source device geometry.
        x=round(round(x/.005)*.005,9); y=round(round(y/.005)*.005,9)
        contacts[node] = dict(node=node,layer=pin["layer"],position_um=[x,y],
                              polygon_um=deepcopy(pin["polygon_um"]),side=side,
                              evidence=pin["evidence"],qualification="pin_geometry_only")
        return [x,y]

    def wire(identifier, layer, net, points, width):
        emitted=[]
        for i,(a,b) in enumerate(zip(points,points[1:])):
            if a != b:
                row=_rectangle(identifier+"_"+str(i),layer,net,a,b,width)
                shapes.append(row); emitted.append(row["id"])
        # Real square junctions preserve width at corners instead of relying
        # on two edge-touching rectangles with a missing quadrant.
        for i,(a,p,b) in enumerate(zip(points,points[1:],points[2:])):
            if (a[0]==p[0]) != (p[0]==b[0]):
                row=_rectangle(identifier+"_bend_"+str(i),layer,net,[p[0]-width/2,p[1]],[p[0]+width/2,p[1]],width)
                shapes.append(row); emitted.append(row["id"])
        return emitted

    def stack(identifier, anchor, net, first="Metal1"):
        source = next(c for c in library["cells"] if c["id"] == "escape_"+first+"_TopMetal2")
        for i,original in enumerate(source["polygons"]):
            shape=deepcopy(original)
            shape.update(id=identifier+"/"+str(i),instance_id=identifier,cell_path="rfic60/"+identifier,
                         source_object_id=source["id"]+"/"+str(i),net_id=net,ownership="em")
            shape["outer_um"]=[_translate(p,anchor) for p in shape["outer_um"]]
            shape["holes_um"]=[[_translate(p,anchor) for p in r] for r in shape["holes_um"]]
            shapes.append(shape)

    # Route points follow the placed pins; pads and the return rail stay fixed.
    q, ci, cb, co, r = anchor["Q1"], anchor["CIN"], anchor["CBYP"], anchor["COUT"], anchor["RSTAB"]
    ml, bw = plan["match_layer"], float(plan["bias_feed_width_um"])
    be = [q[0]-12., q[1]]      # base escape
    m = [r[0], r[1]+10.]       # matching node
    ie = [ci[0]+18., ci[1]]    # input escape
    ce = [q[0]+15., q[1]]      # collector escape
    oe = [co[0]-14., co[1]]    # output capacitor escape
    b=cut("B","left"); c=cut("C","right"); e=cut("E","bottom")
    wire("BASE_CONTACT",8,"BASE",[b,be],.24)
    wire("BASE_R",8,"BASE",[cut("RSTAB_P","bottom"),[r[0],r[1]-5.],[be[0],r[1]-5.],be],.46)
    stack("BASE_ESCAPE",be,"BASE")
    bp=cut("CBYP_P","left")
    wire("BASE_BYPASS",126,"BASE",[bp,[cb[0]-14.,cb[1]],[cb[0]-14.,cb[1]+30.],[be[0],cb[1]+30.],be],2.)
    wire("MATCH_R",8,"MATCH",[cut("RSTAB_N","top"),m],.46)
    stack("MATCH_ESCAPE",m,"MATCH")
    wire("MATCH_BYPASS",67,"MATCH",[cut("CBYP_N","right"),[m[0]+5.,cb[1]],[m[0]+5.,m[1]],m],1.)
    wire("INPUT_ACCESS",67,"MATCH",[cut("CIN_N","right"),ie],1.)
    stack("INPUT_ESCAPE",ie,"MATCH","Metal5")
    ih=ie[1]+parameters["input_meander_height_um"]
    wire("INPUT_MATCH",ml,"MATCH",[ie,[ie[0],ih],[ie[0]+8.,ih],[ie[0]+8.,m[1]],m],parameters["input_line_width_um"])
    wire("BASE_BIAS_FEED",134,"MATCH",[m,[m[0]+10.,m[1]],[m[0]+10.,145.],[30.,145.],[30.,160.],[15.,160.]],bw)
    wire("INPUT_PAD_ACCESS",126,"INPUT",[cut("CIN_P","left"),[10.,ci[1]]],2.)
    stack("INPUT_PAD_STACK",[10.,ci[1]],"INPUT","TopMetal1")
    wire("COLLECTOR_CONTACT",8,"COLLECTOR",[c,ce],.44)
    stack("COLLECTOR_ESCAPE",ce,"COLLECTOR")
    oh=ce[1]+parameters["output_meander_height_um"]
    wire("OUTPUT_MATCH",ml,"COLLECTOR",[ce,[ce[0]+5.,ce[1]],[ce[0]+5.,oh],[oe[0]-4.,oh],[oe[0]-4.,oe[1]],oe],parameters["output_line_width_um"])
    stack("OUTPUT_CAP_ESCAPE",oe,"COLLECTOR","TopMetal1")
    wire("OUTPUT_CAP_ACCESS",126,"COLLECTOR",[oe,cut("COUT_P","left")],2.)
    wire("COLLECTOR_BIAS_FEED",134,"COLLECTOR",[ce,[ce[0]-5.,ce[1]],[ce[0]-5.,150.],[210.,150.],[210.,160.],[225.,160.]],bw)
    wire("OUTPUT_PAD_ACCESS",67,"OUTPUT",[cut("COUT_N","right"),[210.,co[1]]],1.)
    stack("OUTPUT_PAD_STACK",[210.,co[1]],"OUTPUT","Metal5")
    wire("OUTPUT_PAD",134,"OUTPUT",[[210.,co[1]],[230.,co[1]]],3.)
    for node in ("CIN_T","CBYP_T","COUT_T","TAP"):
        p=cut(node,"bottom")
        wire(node+"_RETURN",8,"RETURN",[p,[p[0],20.]],.5)
    wire("RETURN_RAIL",8,"RETURN",[[10.,20.],[230.,20.]],2.)
    wire("EMITTER_RETURN",10,"RETURN",[e,[e[0],20.],[140.,20.]],1.)
    stack("RETURN_ESCAPE",[140.,20.],"RETURN")
    wire("RETURN_PAD",134,"RETURN",[[140.,20.],[140.,10.]],3.)

    # All external fixture references are at real die conductor faces. Pads
    # here are cell access landings, not a fabricated probe-pad/package claim.
    external = {"RF_IN":(134,[10.,80.],"INPUT"), "RF_OUT":(134,[230.,85.],"OUTPUT"),
                "VBIAS":(134,[15.,160.],"MATCH"),"VCC":(134,[225.,160.],"COLLECTOR"),
                "RETURN_PAD":(134,[140.,10.],"RETURN")}
    layers=deepcopy(library["layers"])
    by_layer={row["id"]:row for row in layers}
    conductors=[]
    for shape in shapes:
        if shape["ownership"] != "em": continue
        layer=by_layer[shape["layer_id"]]
        if layer.get("role") not in ("conductor","via"):
            raise ValueError("EM-owned geometry is not a resolved conductor or via")
        conductors.append(dict(object_id=shape["id"],layer_id=shape["layer_id"],outer_um=deepcopy(shape["outer_um"]),
                               holes_um=deepcopy(shape["holes_um"]),z_min_um=layer["z_min_um"],thickness_um=layer["thickness_um"],
                               conductivity_S_m=layer["conductivity_S_m"],relative_permittivity=1.,net_id=shape["net_id"]))
    def contact_objects(layer,xy,net):
        # Contact references are local faces, not every object sharing a name.
        result=[]
        for shape in shapes:
            if shape.get("ownership")!="em" or shape.get("net_id")!=net or shape["layer_id"]!=f"gds:{layer}:0":
                continue
            x0,y0,x1,y1=_bounds([shape])
            if x0-1e-8<=xy[0]<=x1+1e-8 and y0-1e-8<=xy[1]<=y1+1e-8:
                result.append(shape["id"])
        if not result: raise ValueError("Physical terminal has no actual same-layer EM conductor: "+net)
        return result
    return_objects=contact_objects(134,[140.,10.],"RETURN")
    ports=[]
    node_nets=NODE_NETS
    for node in list(contacts)+["RF_IN","RF_OUT","VBIAS","VCC"]:
        if node in contacts:
            contact=contacts[node]; ln=contact["layer"]; xy=contact["position_um"]; net=node_nets[node]
        else: ln,xy,net=external[node]
        layer=by_layer[f"gds:{ln}:0"]
        ports.append(dict(id=node,positive_node=node,negative_node="RETURN_PAD",
                          positive_object_ids=contact_objects(ln,xy,net),negative_object_ids=return_objects,
                          reference_ohm=50.,aperture_um=None,integration_line_um=None,
                          reference_plane=dict(layer_id=layer["id"],contact_position_um=[*xy,layer["z_min_um"]+layer["thickness_um"]/2],
                                               status="source_contact_identified_aperture_pending"),
                          normalization="rms_power_waves",current_direction="into_passive",
                          qualification=dict(status="pending",evidence=[])))
    background=[]
    for dielectric in technology["stack"]["dielectrics"]:
        row=deepcopy(dielectric)
        row.update(object_id="background_"+row["name"],outer_um=[[0.,0.],[240.,0.],[240.,180.],[0.,180.]],
                   holes_um=[],relative_permeability=1.,lateral_bounds_um=deepcopy(ENVELOPE_UM),
                   representation="declared_cell_background_boundary_refinement_pending")
        background.append(row)
    blockers=["Official DRC and independent extracted LVS have not run for this new candidate",
              "Actual device operating point and 60 GHz gain headroom have not been measured for this topology",
              "Compact C/B/E contact geometry is identified; access and local-substrate ownership require independent qualification",
              "BN has no source-defined metal aperture or admitted shared-bulk 3D exclusion boundary",
              "All EM port apertures, return paths and flux normalization require qualification",
              "Remote RETURN_PAD references are unresolved circuit conventions, not admitted die-spanning lumped-port sheets; local return cuts and source rank must be qualified",
              "Broadband material loss laws and three-resolution numerical refinement are not qualified",
              "No PNGF or independent HFSS solve exists for this physical candidate"]
    bounds=_bounds(shapes)
    if bounds[0]<0 or bounds[1]<0 or bounds[2]>240 or bounds[3]>180:
        raise ValueError("Physical candidate escaped the frozen cell envelope")
    layout=dict(schema="metahz.rfic-amplifier-layout/v1",units={"length":"um"},layers=layers,flattened_shapes=shapes,
                labels=labels,instances=instances,physical_pins=pins,bounds_um=bounds,technology=deepcopy(technology["stack"]),
                # Keep the historical logical package identity when this package
                # is captured outside a checkout. ASSET still supplies the data.
                source=dict(revision_id=REVISION,top_cell="rfic60",device_cell_source=str(Path("python") / "metaclaw_solvers" / "rfic_inverse" / "assets" / "seed-layout.yaml")),
                coverage=dict(drc="not_run",lvs="not_run",passive_em="not_extracted",evidence="source_geometry_only"))
    partition=dict(devices=devices,contacts=contacts,external_fixture_scope="50-ohm small-signal cell access; package and bond wires excluded",
                   external_ideal_matching_elements=[],bn=dict(node="BN",physical_aperture=None,exclusion_volume=None,
                   ownership="unchanged npn13G2 local Rsub/Csub plus unqualified external shared substrate",status="pending"),
                   ground_policy="Distinct terminal excitations connect only through solved physical return conductors; BN is not grounded by a label",
                   reference_port_status="pending_local_return_cuts_and_independent_source_rank",
                   local_return_remediation="Use nearest actual return segments for local compact-cut excitations, preserve their distributed connection in EM, and calibrate a full-rank simultaneous-source basis",
                   compact_interiors_have_fields=False)
    scene=dict(schema="metahz.rfic-physical60/1",study_id=STUDY_ID,candidate_id=candidate_id,parent_candidate_id=parent_candidate_id,
                family_id=FAMILY_ID,revision=REVISION,units="um",parameters=parameters,
                lineage=deepcopy(lineage) if lineage is not None else {"kind":"deterministic_engineering_seed","sft_participation":False},
                technology=technology,bias={"collector_supply_V":plan["bias"]["collector_supply_V"],"base_bias_supply_V":plan["bias"]["base_bias_supply_V"],"temperature_C":27.,"selft":1,"operating_point_status":"not_run"},
                layout=layout,numerical_geometry=dict(units="um",conductors=conductors,background_volumes=background),ports=ports,partition=partition,
                domain={"bounds_um":[0.,0.,-153.75,240.,180.,166.1303],"boundary":"radiation"},
                qualification=dict(status="unqualified",blockers=blockers),search_space=deepcopy(SEARCH_SPACE),
                cell_envelope_um=deepcopy(ENVELOPE_UM),netlist=intended_netlist())
    scene["construction_check"]=geometric_routing_check(scene)
    return scene


def compile_unique_candidate60(parameters=None, *, candidate_id="seed60_unique",
                               source_candidate_id="seed60", lineage=None, plan=None):
    """A separate identity revision; every physical primitive is unchanged.

    Historical v1 compilation stays available for exact retained evidence replay.
    Compact IDs include instance, layer and a deterministic instance-local ordinal;
    the original full source-object identity and exact layout index remain recorded.
    No scientific/native evidence is inherited by changing identifiers.
    """
    _identity(candidate_id, "candidate_id")
    if candidate_id == source_candidate_id:
        raise ValueError("An identity revision needs a new candidate ID")
    original = compile_candidate60(parameters, candidate_id=source_candidate_id, lineage=lineage, plan=plan)
    result = deepcopy(original)
    counts, correspondence = {}, []
    for index, shape in enumerate(result["layout"]["flattened_shapes"]):
        previous = shape["id"]
        if shape["ownership"] == "compact_device":
            instance = shape["instance_id"]
            ordinal = counts.get(instance, 0)
            counts[instance] = ordinal + 1
            shape["id"] = f"rfic60/{instance}/{shape['layer_id']}/polygon:{ordinal:05d}"
        correspondence.append(dict(layout_index=index, previous_id=previous, object_id=shape["id"],
                                   layer_id=shape["layer_id"], source_object_id=shape["source_object_id"]))
    for device in result["partition"]["devices"]:
        device["object_ids"] = [shape["id"] for shape in result["layout"]["flattened_shapes"]
            if shape["ownership"] == "compact_device" and shape["instance_id"] == device["id"]]
    result.update(candidate_id=candidate_id, parent_candidate_id=source_candidate_id,
                  revision=UNIQUE_ID_REVISION,
                  lineage=dict(kind="identity_only_revision", source_lineage=deepcopy(original["lineage"]),
                               geometry_changed=False, evidence_inherited=False))
    result["layout"]["source"]["revision_id"] = UNIQUE_ID_REVISION
    result["identity_correspondence"] = dict(schema="metahz.rfic60-layout-identity-revision/1",
        parent_candidate_id=source_candidate_id, parent_revision=REVISION,
        changes="Compact object identifiers only; physical shapes, contacts, nets and models unchanged",
        shapes=correspondence, physical_checks_inherited=False)
    verify_identity_revision(original, result)
    return result


def verify_identity_revision(original, revised):
    """Independently compare the entire candidate after reversing only ID edits.

    Equality establishes physical-input equivalence, not native proof provenance.
    The comparison refuses altered polygons, holes, layers, contacts, net wiring,
    device parameters and any change hidden behind a matching candidate label.
    """
    if (original.get("revision") != REVISION or revised.get("revision") != UNIQUE_ID_REVISION
            or revised.get("candidate_id") == original.get("candidate_id")
            or revised.get("parent_candidate_id") != original.get("candidate_id")):
        raise ValueError("An explicit original-to-new identity revision is required")
    shapes = revised["layout"]["flattened_shapes"]
    previous = original["layout"]["flattened_shapes"]
    ids = [shape["id"] for shape in shapes]
    if len(shapes) != len(previous) or len(set(ids)) != len(ids):
        raise ValueError("Identity revision must retain every shape with a unique ID")
    manifest = revised.get("identity_correspondence", {})
    expected_lineage = dict(kind="identity_only_revision", source_lineage=deepcopy(original["lineage"]),
                            geometry_changed=False, evidence_inherited=False)
    if revised.get("lineage") != expected_lineage:
        raise ValueError("Identity revision lineage must preserve its explicit unqualified scope")
    expected = [dict(layout_index=index, previous_id=old["id"], object_id=new["id"],
                     layer_id=old["layer_id"], source_object_id=old["source_object_id"])
                for index, (old, new) in enumerate(zip(previous, shapes))]
    if (manifest.get("shapes") != expected or manifest.get("parent_candidate_id") != original["candidate_id"]
            or manifest.get("parent_revision") != REVISION or manifest.get("physical_checks_inherited") is not False):
        raise ValueError("Exact indexed source identity correspondence is required")
    restored = deepcopy(revised)
    restored.pop("identity_correspondence")
    for old, new in zip(previous, restored["layout"]["flattened_shapes"]):
        if old["ownership"] != "compact_device" and old["id"] != new["id"]:
            raise ValueError("Identity repair must preserve existing EM conductor IDs")
        new["id"] = old["id"]
    for device in restored["partition"]["devices"]:
        current = next(d for d in revised["partition"]["devices"] if d["id"] == device["id"])
        emitted = [s["id"] for s in shapes if s["ownership"] == "compact_device" and s["instance_id"] == device["id"]]
        if current["object_ids"] != emitted:
            raise ValueError("Compact ownership does not cover its exact unique layout objects")
        device["object_ids"] = next(d for d in original["partition"]["devices"] if d["id"] == device["id"])["object_ids"]
    for key in ("candidate_id", "parent_candidate_id", "revision", "lineage"):
        restored[key] = deepcopy(original[key])
    restored["layout"]["source"]["revision_id"] = original["layout"]["source"]["revision_id"]
    if restored != original:
        raise ValueError("Identity-only revision changed physical or other candidate inputs")
    return dict(identity_only=True, physical_inputs_equal=True, shape_count=len(shapes),
                unique_shape_ids=len(set(ids)), native_checks_inherited=False)


def compile_local_access_candidate60(parameters=None, *, candidate_id="seed60_local_access",
                                     source_candidate_id="seed60_unique", transfer_length_um=0.,
                                     lineage=None, original_candidate_id="seed60", plan=None):
    """New physical return rails and finite local differential compact cuts.

    This is a new layout requiring independent DRC/LVS/DC. The three separate
    semiconductor cuts remain pending: no numerical electrode is inserted into
    the fabrication layout. No source/native result is inherited. An explicitly
    supplied proposal lineage survives both compiler revisions; this records
    provenance, never a new inference or physical-feedback claim. Omission keeps
    the historical deterministic baseline unchanged for retained replay.
    """
    import numpy as np
    from .contract60 import _contains_contact,validate_layout_identities,validate_scene
    from .hfss60 import planar_rectangle
    if type(transfer_length_um) not in (int,float) or transfer_length_um not in (0.,.25,.5):
        raise ValueError("Contact transfer must stay in the prospective 0/.25/.5 um family")
    _identity(candidate_id,"candidate_id")
    if candidate_id==source_candidate_id:
        raise ValueError("Physical access revision requires a new candidate identity")
    scene=compile_unique_candidate60(parameters,candidate_id=source_candidate_id,
        source_candidate_id=original_candidate_id,lineage=lineage,plan=plan)
    source_lineage=deepcopy(scene['lineage'])
    original_count=len(scene["layout"]["flattened_shapes"])
    scene.pop("identity_correspondence")
    shapes=scene["layout"]["flattened_shapes"]
    for side,x,end in (("LEFT",4.,10.),("RIGHT",236.,230.)):
        shapes.append(_rectangle("LOCAL_"+side+"_RETURN_RAIL",134,"RETURN",[x,20.],[x,163.],3.))
        shapes.append(_rectangle("LOCAL_"+side+"_RETURN_LINK",8,"RETURN",[x,20.],[end,20.],2.))
        cell=next(c for c in _library()["cells"] if c["id"]=="escape_Metal1_TopMetal2")
        for index,original in enumerate(cell["polygons"]):
            shape=deepcopy(original); identity=f"LOCAL_{side}_RETURN_ESCAPE/{index}"
            shape.update(id=identity,instance_id="LOCAL_"+side+"_RETURN_ESCAPE",cell_path="rfic60/local_access",
                         source_object_id=cell["id"]+"/"+str(index),net_id="RETURN",ownership="em")
            shape["outer_um"]=[_translate(point,[x,20.]) for point in shape["outer_um"]]
            shape["holes_um"]=[[_translate(point,[x,20.]) for point in ring] for ring in shape["holes_um"]]
            shapes.append(shape)
    by_layer={layer["id"]:layer for layer in scene["layout"]["layers"]}
    for shape in shapes[original_count:]:
        layer=by_layer[shape["layer_id"]]
        scene["numerical_geometry"]["conductors"].append(dict(object_id=shape["id"],layer_id=shape["layer_id"],
            outer_um=deepcopy(shape["outer_um"]),holes_um=deepcopy(shape["holes_um"]),
            z_min_um=layer["z_min_um"],thickness_um=layer["thickness_um"],
            conductivity_S_m=layer["conductivity_S_m"],relative_permittivity=1.,net_id="RETURN"))
    old_ports={port["id"]:port for port in scene["ports"]}
    bodies={body["object_id"]:body for body in scene["numerical_geometry"]["conductors"]}
    ports=[]

    def sheet(identifier,positive,negative,positive_ids,negative_ids,a,b,width_vector):
        # The signed integration path remains negative -> positive. Width is
        # one-sided to stay on the actual PCell contact ends without clipping.
        a=np.asarray(a,float);b=np.asarray(b,float);w=np.asarray(width_vector,float)
        aperture=[a.tolist(),b.tolist(),(b+w).tolist(),(a+w).tolist()]
        if not all(any(_contains_contact(bodies[i],point) for i in negative_ids) for point in (a,a+w)):
            raise ValueError(identifier+": aperture negative edge leaves actual conductor")
        if not all(any(_contains_contact(bodies[i],point) for i in positive_ids) for point in (b,b+w)):
            raise ValueError(identifier+": aperture positive edge leaves actual conductor")
        normal=np.cross(b-a,w);normal/=np.linalg.norm(normal)
        plane=dict(origin_um=a.tolist(),normal=normal.tolist())
        planar_rectangle(aperture,plane,[a.tolist(),b.tolist()])
        port=dict(id=identifier,positive_node=positive,negative_node=negative,
            positive_object_ids=positive_ids,negative_object_ids=negative_ids,reference_ohm=50.,
            aperture_um=aperture,integration_line_um=[a.tolist(),b.tolist()],reference_plane=plane,
            normalization="rms_power_waves",current_direction="into_passive",qualification=dict(status="pending",evidence=[]))
        ports.append(port)

    def contact(node):
        port=old_ports[node];body=bodies[port["positive_object_ids"][0]]
        p=list(port["reference_plane"]["contact_position_um"])
        # Use the actual metal face toward the local counter-terminal, rather
        # than an undocumented center-of-metal port endpoint.
        p[2]=body["z_min_um"] if node not in ("B","C","CIN_T","CBYP_T","COUT_T","RSTAB_P","RSTAB_N","TAP") else body["z_min_um"]+body["thickness_um"]
        xy=body["outer_um"];center=[sum(v[k] for v in xy)/len(xy) for k in range(2)]
        delta=np.array(center)-np.array(p[:2]);length=np.linalg.norm(delta)
        if transfer_length_um:
            if length<transfer_length_um:raise ValueError("Requested reference transfer exceeds physical access")
            p[:2]=(np.array(p[:2])+delta*transfer_length_um/length).tolist()
        return p,port["positive_object_ids"]

    for positive,negative in (("B","E"),("C","E"),("CIN_P","CIN_T"),("CIN_N","CIN_T"),
            ("CBYP_P","CBYP_T"),("CBYP_N","CBYP_T"),("COUT_P","COUT_T"),("COUT_N","COUT_T"),
            ("RSTAB_P","RSTAB_N")):
        a,negative_ids=contact(negative);b,positive_ids=contact(positive)
        d=np.array(b)-np.array(a);w=np.array([-d[1],d[0],0.]);w*=.1/np.linalg.norm(w)
        for sign in (1.,-1.):
            if (all(any(_contains_contact(bodies[i],point) for i in negative_ids) for point in (a,np.array(a)+w*sign))
                and all(any(_contains_contact(bodies[i],point) for i in positive_ids) for point in (b,np.array(b)+w*sign))):
                sheet(positive+"__"+negative,positive,negative,positive_ids,negative_ids,a,b,w*sign);break
        else:raise ValueError("No finite common-width local sheet at the exact contacts: "+positive)
    for identifier,y,source_x,side,reference_x in (("RF_IN",80.,9.,"LEFT",5.5),
            ("VBIAS",160.,15.,"LEFT",5.5),("RF_OUT",85.,230.,"RIGHT",234.5),("VCC",160.,225.,"RIGHT",234.5)):
        z=old_ports[identifier]["reference_plane"]["contact_position_um"][2]-1.
        sheet(identifier,identifier,"LOCAL_RETURN_"+identifier,old_ports[identifier]["positive_object_ids"],
            ["LOCAL_"+side+"_RETURN_RAIL"],[reference_x,y,z],[source_x,y,z],[0.,0.,2.])
        ports[-1]["gds_label"]={"origin_um":old_ports[identifier]["reference_plane"]["contact_position_um"][:2],
                                "layer_id":old_ports[identifier]["reference_plane"]["layer_id"]}
    # Preserve separate semiconductor identities, without asserting a metal
    # terminal or silently binding any of them to the RETURN rail.
    for node,negative in (("Q1_BN","E"),("RSTAB_BN","RSTAB_N"),("TAP_SUB","TAP")):
        ports.append(dict(id=node+"__"+negative,positive_node=node,negative_node=negative,
            positive_object_ids=[],negative_object_ids=old_ports[negative]["positive_object_ids"],
            reference_ohm=50.,aperture_um=None,integration_line_um=None,reference_plane=None,
            normalization="rms_power_waves",current_direction="into_passive",qualification=dict(status="pending",evidence=[])))
    for device in scene["partition"]["devices"]:
        if device["id"] in ("Q1","RSTAB"):device["terminals"]["BN"]=device["id"]+"_BN"
        if device["id"]=="TAP":device["terminals"]["SUB"]="TAP_SUB"
    scene.update(candidate_id=candidate_id,parent_candidate_id=source_candidate_id,revision=LOCAL_ACCESS_REVISION,
        ports=ports,lineage=dict(kind="physical_local_access_revision",geometry_changed=True,evidence_inherited=False))
    if lineage is not None:
        scene['lineage'].update(source_lineage=source_lineage,
            original_candidate_id=original_candidate_id,model_reinvoked=False,
            physical_feedback_claimed=False)
    scene["layout"]["source"]["revision_id"]=LOCAL_ACCESS_REVISION
    scene["layout"]["bounds_um"]=_bounds(shapes)
    scene["domain"]["bounds_um"]=[-1300.,-1300.,-1453.75,1540.,1480.,1466.1303]
    scene["layout"]["coverage"].update(drc="not_run",lvs="not_run",passive_em="not_extracted")
    scene["partition"]["bn"].update(status="separate_exterior_cut_calibration_pending",
        physical_nodes=["Q1_BN","RSTAB_BN","TAP_SUB"],legacy_logical_node="BN")
    scene["partition"]["reference_port_status"]="13 finite local metal sheets; three semiconductor sheets pending"
    scene["partition"]["interface_parameters"]=dict(contact_transfer_length_um=float(transfer_length_um))
    scene["qualification"]=dict(status="unqualified",blockers=[
        "New physical return rails require fresh official DRC and independent extracted LVS",
        "Separated bulk-interface geometry and same-candidate native DC are not admitted",
        "Finite local sheets require source rank, access deembedding and direct flux/power qualification",
        "Complete-network Maxwell refinement and independent HFSS comparison have not run"])
    scene["construction_check"]=geometric_routing_check(scene)
    scene["local_port_clearance"]=validate_local_port_clearance(scene)
    validate_layout_identities(scene);validate_scene(scene)
    return scene


def validate_local_port_clearance(scene):
    """Reject positive-area aperture intersections with actual conductor boxes.

    Touching a terminal at the aperture edge has zero area. This geometric test
    does not establish source normalization or compact access deembedding.
    """
    import numpy as np
    bodies=scene["numerical_geometry"]["conductors"]
    boxes=[]
    for body in bodies:
        ring=body["outer_um"];xs={p[0] for p in ring};ys={p[1] for p in ring}
        if body["holes_um"] or len(ring)!=4 or len(xs)!=2 or len(ys)!=2 or set(map(tuple,ring))!={(x,y) for x in xs for y in ys}:
            raise ValueError("Exact local-sheet clearance requires actual axis-aligned prisms")
        boxes.append([min(xs),min(ys),body["z_min_um"],max(xs),max(ys),body["z_min_um"]+body["thickness_um"]])
    checked=0
    for port in scene["ports"]:
        aperture=port.get("aperture_um")
        if aperture is None:continue
        for body,box in zip(bodies,boxes):
            polygon=[np.array(p,float) for p in aperture]
            for axis,edge,sign in ((0,box[0],1),(0,box[3],-1),(1,box[1],1),(1,box[4],-1),(2,box[2],1),(2,box[5],-1)):
                clipped=[]
                for a,b in zip(polygon,polygon[1:]+polygon[:1]):
                    inside_a=sign*(a[axis]-edge)>=-1e-10;inside_b=sign*(b[axis]-edge)>=-1e-10
                    if inside_a!=inside_b:
                        t=(edge-a[axis])/(b[axis]-a[axis]);clipped.append(a+t*(b-a))
                    if inside_b:clipped.append(b)
                polygon=clipped
            area=0. if len(polygon)<3 else float(np.linalg.norm(sum((np.cross(a,b) for a,b in zip(polygon,polygon[1:]+polygon[:1])),np.zeros(3)))/2)
            if area>1e-8:
                raise ValueError(port["id"]+": finite source sheet crosses conductor "+body["object_id"])
        checked+=1
    return dict(checked_metal_sheets=checked,method="exact_planar_polygon_clipping_against_axis_aligned_prisms",
                source_normalization_verified=False,compact_ownership_verified=False)


def geometric_routing_check(candidate):
    """Check actual rectangular conductor/via contacts independently of routes.

    This strict construction check detects opens and shorts in the new EM
    wiring. It is deliberately not labeled native DRC, extracted LVS or a
    validation of compact-device interiors.
    """
    bodies=candidate["numerical_geometry"]["conductors"]
    bounds=[]
    for body in bodies:
        p=body["outer_um"]
        if body["holes_um"] or len(p)!=4 or len({q[0] for q in p})!=2 or len({q[1] for q in p})!=2:
            raise ValueError("Routing connectivity only admits actual rectangular prisms; no bounding-box geometry substitution")
        bounds.append([min(q[0] for q in p),min(q[1] for q in p),body["z_min_um"],
                       max(q[0] for q in p),max(q[1] for q in p),body["z_min_um"]+body["thickness_um"]])
    parent=list(range(len(bodies)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,a in enumerate(bodies):
        for j,b in enumerate(bodies[:i]):
            overlaps=[min(bounds[i][k+3],bounds[j][k+3])-max(bounds[i][k],bounds[j][k]) for k in range(3)]
            touching=all(d>=-1e-8 for d in overlaps) and sum(d>1e-8 for d in overlaps)>=2
            if touching:
                if a["net_id"]!=b["net_id"]:
                    raise ValueError("Actual conductor short: "+a["object_id"]+" / "+b["object_id"])
                parent[root(i)]=root(j)
    nets={}
    for i,body in enumerate(bodies):nets.setdefault(body["net_id"],set()).add(root(i))
    disconnected=[net for net,groups in nets.items() if len(groups)!=1]
    if disconnected:raise ValueError("Actual conductor open: "+", ".join(disconnected))
    return {"status":"passed","method":"exact_axis_aligned_prism_contact_graph",
            "physical_nets":sorted(nets),"conductor_count":len(bodies),
            "native_drc":False,"independent_lvs":False,"compact_interiors_checked":False}


def intended_netlist():
    """Connectivity intent only; EM conductors are not replaced by ideal L/C."""
    return {"schema":"metahz.rfic60-connectivity-intent/1","independent_lvs":False,
            "compact_devices":[
                {"id":"Q1","model":"npn13G2","nodes":["COLLECTOR","BASE","RETURN","BN"],"Nx":10},
                {"id":"CIN","model":"cap_rfcmim","nodes":["INPUT","MATCH","RETURN"]},
                {"id":"CBYP","model":"cap_rfcmim","nodes":["BASE","MATCH","RETURN"]},
                {"id":"COUT","model":"cap_rfcmim","nodes":["COLLECTOR","OUTPUT","RETURN"]},
                {"id":"RSTAB","model":"rhigh","nodes":["BASE","MATCH","BN"]},
                {"id":"TAP","model":"ptap1","nodes":["RETURN","BN"]}],
            "external_terminals":{"RF_IN":"INPUT","RF_OUT":"OUTPUT","VBIAS":"MATCH","VCC":"COLLECTOR","RETURN_PAD":"RETURN"},
            "passive_matching":"All matching and bias lines are geometry-dependent EM conductors",
            "supply_elements_are_external_fixture":True}


def export_gds60(candidate, destination):
    """Export the same physical rings; native DRC/LVS is a separate operation."""
    import gdstk
    path=Path(destination)
    if path.exists(): raise FileExistsError("Do not overwrite retained candidate GDS")
    if candidate.get("schema")!="metahz.rfic-physical60/1": raise ValueError("Expected canonical physical60 candidate")
    library=gdstk.Library(unit=1e-6,precision=1e-9); cell=library.new_cell("rfic60")
    for shape in candidate["layout"]["flattened_shapes"]:
        _,layer,datatype=shape["layer_id"].split(":");layer=int(layer);datatype=int(datatype)
        polygon=gdstk.Polygon(shape["outer_um"],layer=layer,datatype=datatype)
        pieces=gdstk.boolean(polygon,[gdstk.Polygon(r) for r in shape["holes_um"]],"not",precision=.001,layer=layer,datatype=datatype) if shape["holes_um"] else [polygon]
        cell.add(*pieces)
    for label in candidate["layout"]["labels"]:
        cell.add(gdstk.Label(label["text"],label["origin_um"],layer=label["gds_layer"],texttype=label["texttype"]))
    for port in candidate["ports"]:
        if port["id"] in ("RF_IN","RF_OUT","VBIAS","VCC"):
            plane=port["reference_plane"]
            label=port.get("gds_label")
            origin=label["origin_um"] if label else plane["contact_position_um"][:2]
            layer_id=label["layer_id"] if label else plane["layer_id"]
            cell.add(gdstk.Label(port["id"],origin,layer=int(layer_id.split(":")[1]),texttype=25))
    cell.add(gdstk.Label("VSS",[140.,10.],layer=134,texttype=25))
    path.parent.mkdir(parents=True,exist_ok=True);library.write_gds(path)
    return str(path)
