"""Executable artificial-electrode controls and explicit compact/EM ownership.

These are separately identified numerical fixtures, not additional PDK metal.
They can test finite-material Maxwell port/flux behavior. A completed control
does not qualify an amplifier or identify a unique semiconductor boundary.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import math

from .bulk_calibration60 import box_control_surface, partition_control_surface, validate_descriptor
from .contract60 import SCHEMA, STUDY_ID, validate_native_inputs, validate_scene
from .coupling60 import candidate_binding

CONTROL_SCHEMA = "metahz.rfic60-finite-electrode-control/1"
OWNERSHIP_SCHEMA = "metahz.rfic60-compact-exterior-ownership/1"
COMPOSITION_SCHEMA = "metahz.rfic60-local-composition/1"
CONTROL_REVISION = "finite-electrode-epi-control-v2"
CONTROL_SCOPE = "artificial_electrode_passive_control_only"
CONDUCTIVITIES = (5.8e7, 1.16e8, 2.32e8)
HALOS = (0., .5, 1.)
DEPTHS = (.5, 1., 2.)
TRANSFER_LENGTHS = (0., .25, .5)


def _choice(value, allowed, name):
    if type(value) not in (int, float) or value not in allowed:
        raise ValueError(name + " must be one of the prospectively declared alternatives")
    return float(value)


def _timestamp(value):
    if not isinstance(value, str) or datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is None:
        raise ValueError("A timezone-qualified prospective timestamp is required")
    return value


def _body(identity, bounds, *, net, sigma, epsilon=1., background=False):
    x0,y0,z0,x1,y1,z1 = bounds
    result = dict(object_id=identity, layer_id="engineering_fixture", net_id=net,
        outer_um=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]], holes_um=[],
        z_min_um=z0, thickness_um=z1-z0, conductivity_S_m=sigma,
        relative_permittivity=epsilon, relative_permeability=1., solve_inside=True)
    if background:
        result["loss_tangent"] = 0.
    return result


def _subtract_box(box, cut):
    """Disjoint exact prisms for one axis-aligned set difference."""
    lo=[max(box[q],cut[q]) for q in range(3)]
    hi=[min(box[q+3],cut[q+3]) for q in range(3)]
    if any(lo[q]>=hi[q] for q in range(3)):
        return [list(box)]
    work=list(box); pieces=[]
    for q in range(3):
        if work[q]<lo[q]:
            piece=list(work);piece[q+3]=lo[q];pieces.append(piece);work[q]=lo[q]
        if hi[q]<work[q+3]:
            piece=list(work);piece[q]=hi[q];pieces.append(piece);work[q+3]=hi[q]
    return pieces


def compile_electrode_control(*, created_at, candidate_id="epi_three_electrode_control_v2",
                              halo_um=.5, depth_um=1., conductivity_S_m=5.8e7,
                              domain_scale=1.):
    """Compile a complete three-port passive control, with no active devices.

    Three disjoint electrodes sit in a finite homogeneous EPI prism. Each has
    a real feed neck ending at an ordinary internal lumped sheet. The control
    surface cuts that neck above the sheet: field conduction/displacement there
    measures feed current without omitting an impressed current in the volume.
    The return rail is solved as finite metal, with separate voltage cuts.
    """
    created_at = _timestamp(created_at)
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("A separate calibration candidate identity is required")
    halo = _choice(halo_um, HALOS, "Electrode halo")
    depth = _choice(depth_um, DEPTHS, "Electrode depth")
    sigma = _choice(conductivity_S_m, CONDUCTIVITIES, "Electrode conductivity")
    scale = _choice(domain_scale, (1.,1.5,2.), "Vacuum boundary scale")
    parameters = dict(halo_um=halo, depth_um=depth, conductivity_S_m=sigma, domain_scale=scale)
    rail = _body("cal_return_rail", [-14.,-2.,-depth,14.,-1.,0.], net="RETURN_RAIL", sigma=sigma)
    conductors = [rail]; ports = []; observations = []; boxes = [[-14.,-2.,-depth,14.,-1.,0.]]
    for index,x in enumerate((-8.,0.,8.)):
        node = f"ELECTRODE_{index+1}"; return_node = f"RETURN_CUT_{index+1}"
        body_bounds = [x-2.-halo,4.-halo,-depth,x+2.+halo,8.+halo,0.]
        neck_bounds = [x-1.,1.,-depth,x+1.,4.-halo,0.]
        electrode = _body("cal_"+node,body_bounds,net=node,sigma=sigma)
        neck = _body("cal_"+node+"_feed",neck_bounds,net=node,sigma=sigma)
        conductors.extend((electrode,neck)); boxes.extend((body_bounds,neck_bounds))
        ports.append(dict(id=f"P{index+1}",positive_node=node,negative_node=return_node,
            positive_object_ids=[neck["object_id"]],negative_object_ids=[rail["object_id"]],
            reference_ohm=50.,normalization="rms_power_waves",current_direction="into_passive",
            aperture_um=[[x,-1.,-depth],[x,1.,-depth],[x,1.,0.],[x,-1.,0.]],
            integration_line_um=[[x,-1.,-depth/2],[x,1.,-depth/2]],
            reference_plane=dict(axis="x",position_um=x),
            qualification=dict(status="pending",evidence=[])))
        # The face lies in the real neck and never intersects the source sheet.
        control = [body_bounds[0]-.25,body_bounds[1]-.25,-depth-.25,
                   body_bounds[3]+.25,body_bounds[4]+.25,.25]
        surface = box_control_surface([v*1e-6 for v in control],feed_face="y-",
            feed_uv_bounds_m=[(x-1)*1e-6,-depth*1e-6,(x+1)*1e-6,0.])
        surface = partition_control_surface(surface,[[],[],[-depth*1e-6,0.]])
        observations.append(dict(port_id=f"P{index+1}",electrode_object_id=electrode["object_id"],
            feed_object_id=neck["object_id"],control_surface=surface,
            control_bounds_um=control,feed_material_object_id=neck["object_id"],
            impressed_source_intersects_volume=False,
            material_sampling="one-sided physical material; split every panel at z=-depth and z=0",
            field_convention="rms_exp_positive_j_omega_t",positive_flux="outward",
            incoming_feed_current="negative outward integral on feed patch"))
    epi_pieces=[[-15.,-5.,-3.75,15.,10.,0.]]
    for box in boxes:
        epi_pieces=[piece for original in epi_pieces for piece in _subtract_box(original,box)]
    epi=[_body(f"cal_epi_{index}",box,net=None,sigma=5.,epsilon=11.9,background=True)
         for index,box in enumerate(epi_pieces)]
    # Same physical radiation boundary in both engines. 1300 um exceeds
    # lambda0/4 at the lowest eventual 58 GHz control frequency; it is a
    # starting domain, not evidence of boundary convergence.
    padding=1300.*scale
    domain = [-15.-padding,-5.-padding,-3.75-padding,15.+padding,10.+padding,padding]
    qualification = dict(status="unqualified",blockers=[
        "Artificial passive control only; no semiconductor or amplifier evidence",
        "Native source/flux/power, mesh and cross-solver controls pending"])
    scene = dict(schema=SCHEMA,study_id=STUDY_ID,candidate_id=candidate_id,parent_candidate_id=None,
        family_id="artificial_bulk_control",revision=CONTROL_REVISION,units="um",parameters=parameters,
        lineage=dict(source="prospective_engineering_control",created_at=created_at),
        technology=dict(material_basis="Pinned IHP Academy EPI parameters, finite illustrative EPI extent",
                        EPI=dict(relative_permittivity=11.9,conductivity_S_m=5.)),bias={},layout={},
        numerical_geometry=dict(units="um",conductors=conductors,background_volumes=epi),ports=ports,
        partition=dict(devices=[],compact_interior_em_fields="absent_in_passive_control",
                       numerical_electrodes="artificial_finite_conductivity_not_PDK_metal",
                       return_cuts="Distinct voltage cuts on one explicitly solved finite rail"),
        domain=dict(bounds_um=domain,boundary="radiation"),qualification=qualification,
        calibration_scope=CONTROL_SCOPE)
    validate_native_inputs(scene,purpose="qualification")
    return dict(schema=CONTROL_SCHEMA,created_at=created_at,scene=scene,observations=observations,
        body_material_replacement="Electrode and feed volumes replace EPI once; never additive conductivity",
        exterior_boundary=dict(base_air_padding_um=1300.,current_air_padding_um=padding,
            method="Shared first-order HFSS radiation surface and PNGF PML start",
            adequacy="Prospective domain refinement required; quarter wavelength is not a convergence result"),
        original_amplifier_modified=False,eligible_for_amplifier=False,native_evidence_verified=False,
        gates=dict(original_system_relative_residual_max=1e-10,current_continuity_relative_max=.02,
                   passive_power_relative_max=.02,mesh_levels_min=3,adjacent_complex_s_max=.01,
                   cross_solver_complex_s_max=.03,complex_field_relative_l2_max=.10,
                   artificial_electrode_voltage_nonuniformity_relative_max=.01),
        required_evidence=["Every independent source column and its original equation residual",
            "Full complex high+low E/H states with signed RMS normalization",
            "Feed-neck current and all exterior conduction plus displacement flux",
            "Separate electrode, feed, EPI and radiation powers",
            "Three meshes, vacuum-boundary and artificial-conductivity sensitivity",
            "Independent HFSS on the same exact fixture"],
        prospective_alternatives=dict(halo_um=list(HALOS),depth_um=list(DEPTHS),
            conductivity_S_m=list(CONDUCTIVITIES),domain_scale=[1.,1.5,2.]))


def validate_electrode_control(record):
    """Bind every port/material/observation to the frozen deterministic control."""
    if not isinstance(record,dict) or record.get("schema") != CONTROL_SCHEMA:
        raise ValueError("Complete finite-electrode control record required")
    scene = record.get("scene",{})
    expected = compile_electrode_control(created_at=record.get("created_at"),
        candidate_id=scene.get("candidate_id"),**scene.get("parameters",{}))
    if record != expected:
        raise ValueError("Control geometry, material, feed, observation or evidence scope differs")
    return deepcopy(record)


def compile_parent_ownership(parent, descriptor, *, transfer_length_um=0.):
    """Map full native terminals to distinct external cuts without ideal shorts.

    This freezes an engineering ownership hypothesis for later complete-network
    calibration. It neither edits native cards nor asserts that empirical
    Rsub/Csub has a uniquely known spatial extent. The reference transfer length
    is an explicit Maxwell access extension, never an added fitted R/C branch.
    """
    validate_scene(parent)
    validate_descriptor(descriptor,parent)
    transfer = _choice(transfer_length_um,TRANSFER_LENGTHS,"Contact transfer length")
    original = deepcopy(parent["partition"]["devices"])
    models = {d["id"]:d for d in original}
    if {k:models.get(k,{}).get("model") for k in ("Q1","RSTAB","TAP")} != {
            "Q1":"npn13G2","RSTAB":"rhigh","TAP":"ptap1"}:
        raise ValueError("Pinned four-terminal HBT, three-terminal resistor and two-terminal tap required")
    nodes = {"Q1":("BN","Q1_BN"),"RSTAB":("BN","RSTAB_BN"),"TAP":("SUB","TAP_SUB")}
    mapped = deepcopy(original)
    for device in mapped:
        if device["id"] in nodes:
            terminal,node=nodes[device["id"]]
            device["terminals"][terminal]=node
    nx = models["Q1"]["parameters"]["Nx"]
    if type(nx) is not int or nx <= 0:
        raise ValueError("A finite positive pinned emitter count is required")
    tap = models["TAP"]["parameters"]
    w = float(tap["w_m"])*1e6; l = float(tap["l_m"])*1e6
    if not math.isfinite(w+l) or min(w,l)<=0:
        raise ValueError("Source tap dimensions required")
    return dict(schema=OWNERSHIP_SCHEMA,binding=candidate_binding(parent),
        descriptor=deepcopy(descriptor),original_compact_devices=original,
        mapped_compact_devices=mapped,contact_transfer_length_um=transfer,
        native_terminal_cuts=[dict(device_id=k,native_terminal=t,physical_node=n,
            source_logical_node=models[k]["terminals"][t]) for k,(t,n) in nodes.items()],
        compact_local_terms=dict(Q1=dict(model="npn13G2",Nx=nx,
            Rsub_ohm=300.+100.*nx,Csub_F=2.30e-14-1.50e-15*nx,
            retained="Every native VBIC and access/self-heating term unchanged"),
            RSTAB=dict(model="rhigh",retained="Complete native PLUS0/BN/MINUS0 r3_cmc model"),
            TAP=dict(model="ptap1",geometry_R_ohm=980./(w*l+2*(w+l)),
                     retained="PDK schematic area/perimeter R supplied to unchanged native ptap1")),
        ownership_hypothesis="Entire empirical compact-device response assigned to the selected compact interior; exterior material solved once",
        no_added_local_R_or_C=True,no_ideal_bulk_short=True,
        source_facts=["sg13g2_hbt_mod.lib: Rsub s1 bn = 300+100*Nx; Csub s1 bn = 2.30e-14-1.50e-15*Nx",
            "resistors_mod.lib: rhigh keeps BN; ptap1 contains local R1 from TIE to SUB",
            "utility_functions.py CbTapCalc: tap R is area/perimeter dependent",
            "T03 official measurement provides DUT/open/short with emitter/bulk clamped; no independent contact-short dataset was found"],
        identifiable_from_measurements=False,
        uncertainty=dict(halo_um=list(HALOS),depth_um=list(DEPTHS),
            contact_transfer_length_um=list(TRANSFER_LENGTHS),fitted_native_parameters_allowed=False,
            decision="All admitted alternatives must meet fixed amplifier targets after numerical and observed model-error allowances"),
        required_calibration=["Passive finite-electrode controls and exact field current/power observations",
            "Same Nx8 DUT/open/short accesses and unchanged model, compared with raw and deembedded data",
            "Full amplifier material/port network for each admitted ownership alternative",
            "Fresh candidate DC and full native terminal linearization under separated bulk potentials"],
        status="engineering_ownership_hypothesis_pending_native_calibration",
        physical_eligibility=False,native_evidence_verified=False)


def validate_parent_ownership(record,parent):
    if not isinstance(record,dict) or record.get("schema") != OWNERSHIP_SCHEMA:
        raise ValueError("Explicit parent-bound compact/exterior ownership record required")
    expected = compile_parent_ownership(parent,record.get("descriptor"),
        transfer_length_um=record.get("contact_transfer_length_um"))
    if record != expected:
        raise ValueError("Native terminal, local ownership, source binding or sensitivity differs")
    return deepcopy(record)


def compile_composition_manifest(scene):
    """Freeze the local differential basis without mutating a checked layout.

    Selecting coordinates neither changes the full native Y matrices nor
    qualifies missing bulk ports. An importer must still admit actual DC, EM,
    model and boundary-control evidence for this exact bound scene.
    """
    from .design60 import LOCAL_ACCESS_REVISION,compile_local_access_candidate60
    if scene.get("revision")!=LOCAL_ACCESS_REVISION:
        raise ValueError("Local access composition requires its exact physical compiler revision")
    expected=compile_local_access_candidate60(scene["parameters"],candidate_id=scene["candidate_id"],
        source_candidate_id=scene["parent_candidate_id"],
        transfer_length_um=scene["partition"]["interface_parameters"]["contact_transfer_length_um"])
    if scene!=expected:
        raise ValueError("Composition scene differs from the deterministic physical access compiler")
    references={"Q1":"E","CIN":"TIE","CBYP":"TIE","COUT":"TIE","RSTAB":"MINUS0","TAP":"TIE"}
    devices=[]
    for device in scene["partition"]["devices"]:
        terminal=references[device["id"]];node=device["terminals"][terminal]
        basis=[]
        for name,positive in device["terminals"].items():
            if name==terminal:continue
            matches=[p for p in scene["ports"] if p["positive_node"]==positive and p["negative_node"]==node]
            if len(matches)!=1:raise ValueError("Missing or repeated exact local compact voltage coordinate")
            basis.append(dict(native_terminal=name,positive_node=positive,negative_node=node,port_id=matches[0]["id"]))
        devices.append(dict(device_id=device["id"],model=device["model"],parameters=deepcopy(device["parameters"]),
            terminal_nodes=deepcopy(device["terminals"]),reference_terminal=terminal,
            reference_node=node,voltage_coordinates=basis))
    return dict(schema=COMPOSITION_SCHEMA,binding=candidate_binding(scene),
        port_basis="per_device_differential",devices=devices,
        passive_port_order=[p["id"] for p in scene["ports"]],external_port_ids=["RF_IN","RF_OUT"],
        supply_port_ids=["VBIAS","VCC"],
        return_policy="Each source/load uses its actual negative port cut; no ideal ties among distinct return cuts",
        native_response_policy="Complete unchanged native terminal Y and current reconstruction, including the reference row",
        required_dc_policy="Fresh exact-layout metal and exterior-bulk conductance with Q1_BN/RSTAB_BN/TAP_SUB separate",
        canonical_scene_modified=False,physical_eligibility=False,native_evidence_verified=False)


def validate_composition_manifest(record,scene):
    if not isinstance(record,dict) or record.get("schema")!=COMPOSITION_SCHEMA:
        raise ValueError("Explicit candidate-bound local composition manifest required")
    if record!=compile_composition_manifest(scene):
        raise ValueError("Composition binding, node reference or physical evidence scope differs")
    return deepcopy(record)
