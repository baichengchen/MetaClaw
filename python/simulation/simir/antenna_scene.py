"""Deterministic SI antenna scene to canonical HFSS SimIR; no native imports."""
from __future__ import annotations

from metaclaw_core.antenna_scene import validate_scene, validate_candidate, validate_hfss_setup

from .design_builders import DesignDocument, digest
from .models import material_from_em_properties


def validate_hfss_numerics(value):
    """Explicit FEM choices, kept outside the physical scene and historical runs."""
    import math
    if not isinstance(value, dict) or set(value) - {'conductor_model', 'global_length_m', 'copper_length_m', 'port_length_m', 'execution_policy', 'batch_resources', 'copper_mesh_observation', 'mesh_only_diagnostic', 'algebraic_diagnostic', 'complex_vector_probe', 'port_profile', 'port_profile_offset_m', 'builtin_power_diagnostic', 'nested_flux_boxes', 'radiation_flux_box', 'port_current_contour', 'trace_rank_diagnostic', 'iteration_channel', 'canonical_iteration_sequence', 'resident_fresh_repeats', 'resident_mesh_policy', 'linear_solver', 'iterative_residual', 'port_accuracy_percent', 'retained_export', 'copper_skin_depth_m', 'copper_skin_layers', 'copper_skin_surface_length_m', 'copper_skin_operation_grouping', 'radiation_padding_m', 'field_samples', 'power_frequencies_hz', 'copper_union', 'geometry_transition_policy', 'adaptive_continuation'}:
        raise ValueError('Unknown antenna HFSS numerical setting')
    if value.get('conductor_model', 'volume') not in ('volume', 'surface_impedance'):
        raise ValueError('Finite antenna copper requires declared volume or surface_impedance conductivity')
    out = {'conductor_model': value.get('conductor_model', 'volume')}
    if 'power_frequencies_hz' in value:
        # Explicit power/radiation anchor roster. Absent means the existing
        # default: every native RF sample is integrated. The anchors must be
        # exact members of the scene RF roster; build_antenna_scene checks that.
        anchors = value['power_frequencies_hz']
        if (not isinstance(anchors, list) or not 1 <= len(anchors) <= 121
                or any(type(f) not in (int, float) or not math.isfinite(f) or f <= 0 for f in anchors)
                or any(a >= b for a, b in zip(anchors, anchors[1:]))):
            raise ValueError('power_frequencies_hz must be a nonempty, bounded, strictly increasing list of finite positive frequencies')
        out['power_frequencies_hz'] = list(anchors)
    if 'canonical_iteration_sequence' in value:
        from simulation.adapters.hfss_construction.antenna_canonical_sequence import controls
        if (value.get('execution_policy')!='isolated_readonly_dso_v1'
                or value.get('geometry_transition_policy')!='patch_eng_v2_copper_tiles_v1'
                or 'batch_resources' not in value
                or {'iteration_channel','resident_fresh_repeats','retained_export','trace_rank_diagnostic',
                    'mesh_only_diagnostic','algebraic_diagnostic'}.intersection(value)):
            raise ValueError('Canonical iteration sequence requires the fresh isolated patch batch route')
        out['canonical_iteration_sequence']=controls(value['canonical_iteration_sequence'])
    if 'copper_union' in value:
        if value['copper_union'] != 'face_connected_v1':
            raise ValueError('Copper union requires explicit face_connected_v1 finite-conductor realization')
        out['copper_union'] = value['copper_union']
    if 'geometry_transition_policy' in value:
        if value['geometry_transition_policy'] != 'patch_eng_v2_copper_tiles_v1' or value.get('copper_union') != 'face_connected_v1':
            raise ValueError('Explicit copper-roster transition requires face-connected copper union')
        out['geometry_transition_policy'] = value['geometry_transition_policy']
    if 'field_samples' in value:
        from simulation.adapters.hfss_construction.antenna_field_samples import controls
        out['field_samples'] = controls(value['field_samples'])
    if 'algebraic_diagnostic' in value:
        from simulation.adapters.hfss_construction.antenna_algebraic_diagnostic import controls
        forbidden={'trace_rank_diagnostic','mesh_only_diagnostic','batch_resources','iteration_channel',
            'resident_fresh_repeats','port_profile','port_profile_offset_m','port_current_contour',
            'complex_vector_probe','nested_flux_boxes','builtin_power_diagnostic','copper_mesh_observation'}
        if ('retained_export' not in value or value.get('execution_policy')!='isolated_readonly_dso_v1'
            or forbidden.intersection(value) or 'radiation_flux_box' not in value):
            raise ValueError('Algebraic diagnostic requires one isolated retained copy and frozen required flux extraction')
        out['algebraic_diagnostic']=controls(value['algebraic_diagnostic'])
    if 'complex_vector_probe' in value:
        from simulation.adapters.hfss_construction.antenna_vector_probe import controls
        if 'retained_export' not in value or value.get('execution_policy')!='isolated_readonly_dso_v1':
            raise ValueError('Complex-vector probe requires isolated retained fields')
        out['complex_vector_probe']=controls(value['complex_vector_probe'])
    if 'copper_mesh_observation' in value:
        if type(value['copper_mesh_observation']) is not bool or out['conductor_model']!='volume':
            raise ValueError('Explicit copper mesh observation requires the volume model')
        out['copper_mesh_observation']=value['copper_mesh_observation']
    if 'batch_resources' in value:
        from simulation.adapters.hfss_construction.antenna_batch_solve import controls
        # The donor's own original batch request may accompany retained_export
        # only for the explicitly scoped adaptive continuation; the auxiliary
        # request lives inside that control and never here.
        if value.get('execution_policy')!='isolated_readonly_dso_v1' or {
            'resident_fresh_repeats','iteration_channel','trace_rank_diagnostic'}.intersection(value) or (
            'retained_export' in value and 'adaptive_continuation' not in value):
            raise ValueError('Owned batch resources require one fresh isolated evaluation')
        out['batch_resources']=controls(value['batch_resources'])
    if 'adaptive_continuation' in value:
        from simulation.adapters.hfss_construction.antenna_adaptive_continuation import CONFLICTS, controls
        recovery=value.get('retained_export')
        if (not isinstance(recovery,dict) or recovery.get('action')!='reopen_existing_solution_only'
            or value.get('execution_policy')!='isolated_readonly_dso_v1'
            or CONFLICTS.intersection(value) or 'radiation_flux_box' not in value):
            raise ValueError('Adaptive continuation requires one isolated retained copy of a closed original and frozen required flux extraction')
        out['adaptive_continuation']=controls(value['adaptive_continuation'])
    if 'trace_rank_diagnostic' in value:
        from simulation.adapters.hfss_construction.antenna_trace_rank import controls
        from copy import deepcopy
        if 'retained_export' not in value or value.get('execution_policy')!='isolated_readonly_dso_v1':
            raise ValueError('Auxiliary trace rank requires copied owned solved state')
        out['trace_rank_diagnostic']=deepcopy(controls(value['trace_rank_diagnostic']))
    if 'mesh_only_diagnostic' in value:
        from simulation.adapters.hfss_construction.antenna_mesh_diagnostic import controls
        from copy import deepcopy
        if ('retained_export' not in value or value.get('execution_policy')!='isolated_readonly_dso_v1'
            or out['conductor_model']!='volume'
            or {'trace_rank_diagnostic','batch_resources','iteration_channel','resident_fresh_repeats'}.intersection(value)):
            raise ValueError('Mesh-only diagnostic requires an isolated copied finite-volume design')
        out['mesh_only_diagnostic']=deepcopy(controls(value['mesh_only_diagnostic']))
    if 'port_current_contour' in value:
        from simulation.adapters.hfss_construction.antenna_port_current import controls
        from copy import deepcopy
        out['port_current_contour']=deepcopy(controls(value['port_current_contour']))
    if 'iteration_channel' in value:
        from metaclaw_core.antenna_iteration_channel import validate
        from copy import deepcopy
        validate(value['iteration_channel'])
        if value.get('execution_policy')!='isolated_readonly_dso_v1' or 'retained_export' in value:
            raise ValueError('Iteration channel requires an owned fresh isolated session')
        out['iteration_channel']=deepcopy(value['iteration_channel'])
    for flux_key, minimum_levels in (('nested_flux_boxes',2),('radiation_flux_box',1)):
        if flux_key not in value:continue
        from copy import deepcopy
        boxes=value[flux_key] if flux_key=='nested_flux_boxes' else [value[flux_key]]
        if not isinstance(boxes,list) or not boxes:
            raise ValueError('nested_flux_boxes requires explicit closed boxes')
        ids=set()
        for box in boxes:
            if not isinstance(box,dict) or set(box)!={'id','bounds_m','samples_per_axis'}:
                raise ValueError('Unknown nested flux box control')
            name,bounds,counts=box['id'],box['bounds_m'],box['samples_per_axis']
            if (not isinstance(name,str) or not name or not name.replace('_','').replace('-','').isalnum() or name in ids
                or not isinstance(bounds,list) or len(bounds)!=6
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in bounds)
                or any(bounds[2*a]>=bounds[2*a+1] for a in range(3))
                or not isinstance(counts,list) or len(counts)<minimum_levels
                or any(type(n) is not int or not 4<=n<=512 for n in counts)
                or any(a>=b for a,b in zip(counts,counts[1:]))):
                raise ValueError('Invalid explicit nested flux box')
            ids.add(name)
        out[flux_key]=deepcopy(value[flux_key])
    if 'retained_export' in value:
        from pathlib import Path
        recovery = value['retained_export']
        if isinstance(recovery, dict) and recovery.get('action') == 'reopen_adaptive_pass_snapshot_only':
            # Typed saved adaptive-pass snapshot: closed fields, no request-selected
            # solution, module or callback; auxiliary native work is refused.
            from simulation.adapters.hfss_construction.antenna_adaptive_pass import controls
            out['retained_export'] = controls(recovery, value)
        elif (not isinstance(recovery, dict) or set(recovery) != {'action','source_run_root'}
            or recovery['action'] != 'reopen_existing_solution_only'
            or not isinstance(recovery['source_run_root'],str) or not Path(recovery['source_run_root']).is_absolute()
            or value.get('execution_policy') != 'isolated_readonly_dso_v1'
            or 'resident_fresh_repeats' in value):
            raise ValueError('Retained antenna export requires one explicit owned source and forbids fresh repeats')
        else:
            out['retained_export'] = dict(recovery)
    if 'linear_solver' in value:
        if value['linear_solver'] not in ('direct', 'iterative'):
            raise ValueError('Unknown HFSS linear solver')
        out['linear_solver'] = value['linear_solver']
    if ('iterative_residual' in value) != (value.get('linear_solver') == 'iterative'):
        raise ValueError('Explicit iterative residual is required only for iterative solver')
    for key, maximum in (('iterative_residual',1.),('port_accuracy_percent',100.)):
        if key in value:
            number=value[key]
            if type(number) not in (int,float) or not math.isfinite(number) or not 0 < number <= maximum:
                raise ValueError(key + ' must be finite and positive within its native range')
            out[key]=float(number)
    if 'resident_fresh_repeats' in value:
        if type(value['resident_fresh_repeats']) is not int or value['resident_fresh_repeats'] < 1:
            raise ValueError('resident_fresh_repeats must be a positive integer')
        if value.get('execution_policy') != 'isolated_readonly_dso_v1':
            raise ValueError('Resident fresh solves require the isolated owned execution policy')
        out['resident_fresh_repeats'] = value['resident_fresh_repeats']
    if 'resident_mesh_policy' in value:
        if 'resident_fresh_repeats' not in value or value['resident_mesh_policy'] not in ('rebuild', 'retain_mesh_clear_fields'):
            raise ValueError('Explicit resident mesh policy requires repeated fresh solves')
        out['resident_mesh_policy'] = value['resident_mesh_policy']
    if 'port_profile' in value:
        if type(value['port_profile']) is not bool:
            raise ValueError('port_profile must be a boolean')
        out['port_profile'] = value['port_profile']
    if 'builtin_power_diagnostic' in value:
        if type(value['builtin_power_diagnostic']) is not bool:
            raise ValueError('builtin_power_diagnostic must be a boolean')
        out['builtin_power_diagnostic']=value['builtin_power_diagnostic']
    if 'port_profile_offset_m' in value:
        number=value['port_profile_offset_m']
        if value.get('port_profile') is not True or type(number) not in (int,float) or not math.isfinite(number) or number <= 0:
            raise ValueError('port_profile_offset_m requires a positive explicit distance and port_profile')
        out['port_profile_offset_m']=float(number)
    if 'execution_policy' in value:
        if value['execution_policy'] != 'isolated_readonly_dso_v1':
            raise ValueError('Unknown antenna native execution policy')
        out['execution_policy'] = value['execution_policy']
    skin_keys = {'copper_skin_depth_m', 'copper_skin_layers', 'copper_skin_surface_length_m'}
    if 'copper_skin_operation_grouping' in value:
        if not skin_keys<=set(value) or value['copper_skin_operation_grouping'] not in ('per_conductor','per_face'):
            raise ValueError('Explicit skin grouping requires complete skin controls')
        out['copper_skin_operation_grouping']=value['copper_skin_operation_grouping']
    if skin_keys.intersection(value):
        if not skin_keys <= set(value) or out['conductor_model'] != 'volume':
            raise ValueError('Copper skin mesh requires all three controls and the finite volume model')
        if type(value['copper_skin_layers']) is not int or not 2 <= value['copper_skin_layers'] <= 5:
            raise ValueError('Copper skin mesh requires 2 through 5 graded layers')
        out['copper_skin_layers'] = value['copper_skin_layers']
    if 'radiation_padding_m' in value:
        # Explicit HFSS exterior truncation distance in metres. It is a solve
        # numerical setting that moves only the vacuum Region: it never edits
        # scene.boundary.padding_m and is never a retained extraction diagnostic.
        number = value['radiation_padding_m']
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError('radiation_padding_m must be a finite strictly positive distance in metres')
        out['radiation_padding_m'] = float(number)
    for key in ('global_length_m', 'copper_length_m', 'port_length_m', 'copper_skin_depth_m', 'copper_skin_surface_length_m'):
        if key in value:
            number = value[key]
            if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
                raise ValueError(key + ' must be finite and positive')
            out[key] = float(number)
    return out


def physical_envelope(scene, candidate):
    """SI envelope of every body HFSS receives: dielectrics, fixed or selected
    conductors and port apertures; the same roster as the generic boundary plan
    and the closed-box export (`antenna_flux_surfaces.physical_and_exterior`)."""
    selected = set(candidate['conductor_ids'])
    bodies = [row['bounds_m'] for row in scene['dielectrics']]
    bodies += [row['bounds_m'] for row in scene['conductors'] if row['role'] == 'fixed' or row['id'] in selected]
    bodies += [port['sheet_bounds_m'] for port in scene['ports']]
    return [min(b[2*a] for b in bodies) if side == 0 else max(b[2*a+1] for b in bodies)
            for a in range(3) for side in (0, 1)]


def exterior_envelope(physical, padding_m):
    """Uniformly padded vacuum Region bounds in the same [lo, hi] per-axis order."""
    return [v - padding_m if i % 2 == 0 else v + padding_m for i, v in enumerate(physical)]


def unsupported_antenna_physics(scene):
    """Physics the current HFSS compiler cannot preserve in its native model."""
    requirements = []
    if scene["boundary"]["type"] != "open":
        requirements.append("HFSS antenna route requires boundary.type=open; explicit exterior faces are unsupported")
    if any(port.get('representation')=='uniform_current_profile_v1' for port in scene['ports']):
        requirements.append('HFSS modal lumped port cannot preserve an explicitly uniform-current source profile')
    if scene.get("excitations"):
        sources = scene['excitations']
        finite = all(row.get('constitutive_model') == 'finite_conductivity' for row in scene['conductors'])
        if not (finite and len(sources) == 1 and sources[0].get('kind') == 'lumped_voltage'
                and sources[0].get('port_id') == scene['ports'][0]['id']):
            requirements.append("HFSS antenna route cannot preserve this independent excitation; one finite-conductor Thevenin source at its declared lumped port is supported")
    if any("epsilon_r_diagonal" in row or "mu_r_diagonal" in row for row in scene["materials"]):
        requirements.append("HFSS antenna route requires scalar permittivity and permeability")
    return requirements


def validate_geometry_transitions(scene, candidate, cases, numerics):
    """Validate source-preserving bounds or explicitly declared copper-roster edits."""
    from simulation.adapters.hfss_construction.antenna_transitions import validate_requests
    result=validate_requests(scene,candidate,cases,numerics)
    if any(unsupported_antenna_physics(case['scene']) for case in result):
        raise ValueError('Transition contains unsupported antenna physics')
    return result


def build_antenna_scene(request, *, created_at):
    if not isinstance(request, dict) or not {"scene", "candidate"} <= set(request) or set(request) - {"scene", "candidate", "hfss_setup", "hfss_numerics", "hfss_transitions"}:
        raise ValueError("Antenna request requires scene, candidate and optional HFSS settings only")
    scene = validate_scene(request["scene"])
    unsupported = unsupported_antenna_physics(scene)
    if unsupported:
        raise ValueError("; ".join(unsupported))
    candidate = validate_candidate(scene, request["candidate"])
    setup = (validate_hfss_setup(request['hfss_setup'], frequencies_hz=scene['frequencies_hz'])
             if 'hfss_setup' in request else None)
    numerics = validate_hfss_numerics(request['hfss_numerics']) if 'hfss_numerics' in request else None
    transitions = (validate_geometry_transitions(scene, candidate, request['hfss_transitions'], numerics or {})
                   if 'hfss_transitions' in request else None)
    exterior_padding_m = scene['boundary']['padding_m']
    if numerics and 'radiation_padding_m' in numerics:
        # Only the vacuum exterior moves. The physical scene keeps its own
        # padding_m; every monitor keeps its declared coordinates and sampling.
        exterior_padding_m = numerics['radiation_padding_m']
        physical = physical_envelope(scene, candidate)
        exterior = exterior_envelope(physical, exterior_padding_m)
        from simulation.adapters.hfss_construction.antenna_flux_surfaces import validate_boxes
        for flux_key, minimum_levels in (('nested_flux_boxes', 2), ('radiation_flux_box', 1)):
            if flux_key in numerics:
                boxes = numerics[flux_key] if flux_key == 'nested_flux_boxes' else [numerics[flux_key]]
                # The same closed-box rule the export applies against the measured
                # Region, applied here so an incompatible box fails before launch.
                # Requests without the override keep their historical behaviour.
                validate_boxes(boxes, physical, exterior, minimum_levels=minimum_levels)
    if numerics and 'field_samples' in numerics:
        from simulation.adapters.hfss_construction.antenna_field_samples import validate_request
        validate_request(numerics['field_samples'], scene, candidate, padding_m=exterior_padding_m)
    if numerics and 'power_frequencies_hz' in numerics:
        # Every anchor is one exact declared RF sample; nothing is interpolated.
        roster = scene['frequencies_hz']
        if any(sum(f == anchor for f in roster) != 1 for anchor in numerics['power_frequencies_hz']):
            raise ValueError('power_frequencies_hz must select exact members of the scene RF roster')
    request = {"scene": scene, "candidate": candidate}
    if setup is not None:
        request['hfss_setup'] = setup
    if numerics is not None:
        request['hfss_numerics'] = numerics
    if transitions is not None:
        request['hfss_transitions'] = transitions
    finite = any(row.get('constitutive_model') == 'finite_conductivity' for row in scene['conductors'])
    if numerics and 'copper_skin_depth_m' in numerics and not all(
        row.get('constitutive_model') == 'finite_conductivity' for row in scene['conductors']):
        raise ValueError('Copper skin mesh requires every physical conductor to be finite conductivity')
    summary = ("Finite open antenna; explicitly declared dielectric and conductor laws; one uncalibrated 50-ohm modal lumped port" if finite else
               "Finite open antenna; declared dielectric boxes and selected ideal PEC geometry; one 50-ohm modal lumped port")
    document = DesignDocument(request, summary, created_at=created_at, design_kind="antenna_scene")
    materials = {}
    for index, material in enumerate(scene["materials"]):
        loss = material["loss"]
        props = {"eps_r": material["epsilon_r"], "mu_r": material["mu_r"],
                 "sigma_S_m": loss.get("sigma_s_m", 0), "loss_tangent": loss.get("tan_delta", 0)}
        row = material_from_em_properties(f"antenna_material_{index}", props, source_ref="source_user")
        document.materials.append(row)
        materials[material["id"]] = row["id"]
    mapping = {}
    refinements = []
    pec_interior_material = None
    # The common finite-difference mesh remains part of the immutable request.
    # HFSS resolves thin objects through native tetrahedral geometry/adaptation.
    # A globally thin copper/PML axis must not force the whole housing into a
    # micron-sized mesh. Bound in-plane lengths and dielectric wavelength.
    shortest_wavelength_mm = 299792458./max(scene["frequencies_hz"])*1000/max(
        [1.] + [(row["epsilon_r"]*row["mu_r"])**.5 for row in scene["materials"]])
    mesh_mm = (numerics or {}).get('global_length_m', shortest_wavelength_mm/10000)*1000
    volume_objects = []
    def node(source_id, bounds, name, material=None, pec=False):
        nonlocal pec_interior_material
        center = [(bounds[2*i]+bounds[2*i+1])*500 for i in range(3)]
        size = [(bounds[2*i+1]-bounds[2*i])*1000 for i in range(3)]
        orientation = None
        if 0 in size:
            normal = size.index(0)
            orientation = ("YZ", "ZX", "XY")[normal]
            # Native plane size follows its orientation order (ZX is Z then X).
            axes = ((1, 2), (2, 0), (0, 1))[normal]
            size = [size[i] for i in axes]
        if pec and orientation is None:
            # Closed six-face PEC is an ideal exclusion boundary. The enclosed
            # vacuum is unexcited; no finite copper conductivity is invented.
            if pec_interior_material is None:
                pec_interior_material = document.material("pec_closed_interior", 1, 0)
            material = pec_interior_material
        identifier = document.node(name, center, size, material=material, orientation=orientation, pec=pec and orientation is not None)
        if pec and orientation is None:
            for side in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
                document.boundaries.append({"id": "pec_"+name+"_"+side, "kind": "pec", "target": identifier, "properties": {"side": side}})
        mapping[source_id] = identifier
        positive = [bounds[i+1]-bounds[i] for i in (0, 2, 4) if bounds[i+1] > bounds[i]]
        in_plane = sorted(positive)[-2:]
        refinements.append({"id": "mesh_"+name, "target": identifier,
                            "max_cell_size": {"value": min(mesh_mm, min(in_plane)*500), "unit": "mm"}})
        return identifier
    for index, row in enumerate(scene["dielectrics"]):
        node(row["id"], row["bounds_m"], f"dielectric_{index}", materials[row["material_id"]])
    selected = set(candidate["conductor_ids"])
    for index, row in enumerate(scene["conductors"]):
        if row["role"] == "fixed" or row["id"] in selected:
            if row.get('constitutive_model') == 'finite_conductivity':
                # Separate definitions bind each actual finite solid to its
                # SolveInside=true readback without relying on name heuristics.
                material = next(m for m in scene['materials'] if m['id'] == row['material_id'])
                sigma = material['loss'].get('sigma_s_m')
                if row['kind'] != 'solid' or type(sigma) not in (int, float) or sigma <= 0:
                    raise ValueError('Finite conductor requires a solid and positive conductivity')
                spec = material_from_em_properties(f'antenna_copper_{index}', {
                    'eps_r': material['epsilon_r'], 'mu_r': material['mu_r'],
                    'sigma_S_m': sigma, 'loss_tangent': 0}, source_ref='source_user')
                document.materials.append(spec)
                identifier = node(row['id'], row['bounds_m'], f'conductor_{index}', material=spec['id'])
                volume_objects.append({'candidate_id': candidate['id'], 'node_id': identifier,
                    'canonical_object_id': row['id'], 'role': 'conductor', 'family': 'antenna'})
                if (numerics or {}).get('conductor_model') == 'surface_impedance':
                    volume_objects[-1]['model'] = 'surface_impedance'
                    # The finite copper solid remains, but SolveInside is false:
                    # refine its exterior mesh rather than an excluded volume.
                    refinements[-1]['inside_selection'] = False
                if numerics and 'copper_length_m' in numerics:
                    refinements[-1]['max_cell_size'] = {'value': numerics['copper_length_m']*1000, 'unit': 'mm'}
            else:
                node(row["id"], row["bounds_m"], f"conductor_{index}", pec=True)
    port = scene["ports"][0]
    aperture = node("__port_aperture", port["sheet_bounds_m"], "port_aperture")
    if numerics and 'port_length_m' in numerics:
        refinements[-1]['max_cell_size'] = {'value': numerics['port_length_m']*1000, 'unit': 'mm'}
    conductors = {row["id"]: row for row in scene["conductors"]}
    def terminal(ids, point):
        return next(mapping[identifier] for identifier in ids if all(
            conductors[identifier]["bounds_m"][2*i]-1e-12 <= point[i] <= conductors[identifier]["bounds_m"][2*i+1]+1e-12 for i in range(3)))
    line = port["integration_line_m"]
    frequencies = scene["frequencies_hz"]
    adaptive = (setup['adaptive_frequency_hz'] if setup is not None else frequencies[len(frequencies)//2]) / 1e9
    document.excitations.append({"id": "P1", "kind": "lumped_port", "frame": "world", "target_node": aperture,
        "frequency": {"value": adaptive, "unit": "GHz"}, "power": {"value": 1, "unit": "W"},
        "modal_contract": {"phase": {"value": 0, "unit": "deg"}},
        "waveform": {"integration_line": {"start": [v*1000 for v in line[0]], "end": [v*1000 for v in line[1]]},
                     "signal_node": terminal(port["positive_conductor_ids"], line[0]),
                     "reference_node": terminal(port["negative_conductor_ids"], line[1]),
                     "impedance": {"value": 50, "unit": "ohm"}, "renormalize": True, "deembed": False}})
    document.boundaries.append({"id": "open_radiation", "kind": "radiation", "target": "domain",
                                "properties": {"all_sides": True, "padding": {"value": exterior_padding_m*1000, "unit": "mm"}}})
    exterior_material = document.material('antenna_exterior_vacuum', 1., 0.) if finite else None
    simir = document.finish(adaptive, frequencies[0]/1e9, frequencies[-1]/1e9, refinements,
                            frequencies_hz=frequencies, hfss_setup=setup)
    if numerics and 'field_samples' in numerics:
        # PEC reference studies also need retained fields at every discrete
        # sample; otherwise a completed RF sweep cannot satisfy its E/H request.
        simir['studies'][0]['sweeps'][0].update(save_fields=True, save_rad_fields=True)
    if finite:
        simir['metadata']['antenna_finite_conductivity'] = {
            'schema': 'metaclaw.antenna-finite-conductivity/1',
            'representation': (numerics or {}).get('conductor_model', 'volume'),
            'objects': volume_objects, 'required_outputs': ['complex_s11', 'radiation_power', 'copper_loss', 'dielectric_loss'],
            'exterior_material_id': exterior_material, 'approximation_qualified': False}
        simir['studies'][0]['sweeps'][0].update(save_fields=True, save_rad_fields=True)
        if scene.get('excitations'):
            source = scene['excitations'][0]
            simir['metadata']['antenna_source_normalization'] = {
                'schema': 'metaclaw.antenna-source-normalization/1',
                'physical_source': source, 'physical_interpretation': 'peak Thevenin voltage in series with reference impedance',
                'reference_ohm': port['reference_ohm'], 'native_incident_power_w': 1., 'native_phase_deg': 0.,
                'physical_incident_power_w': source['amplitude_v']**2/(8*port['reference_ohm']),
                'field_amplitude_scale': source['amplitude_v']/(8*port['reference_ohm'])**.5,
                'field_phase_rad': source['phase_rad'], 'port_equivalence_qualified': False}
    if transitions is not None:
        cases = []
        for case in transitions:
            target = dict(scene=case['scene'], candidate=case['candidate'], hfss_numerics=numerics)
            if setup is not None: target['hfss_setup'] = setup
            cases.append({'id': case['id'], 'simir': build_antenna_scene(target, created_at=created_at)['simir']})
        simir['metadata']['antenna_fixed_geometry_transitions'] = {
            'schema': 'metaclaw.hfss-fixed-geometry-roster/1', 'cases': cases,
            'reuse': {'desktop': True, 'mesh': False, 'factorization': False, 'basis': False, 'saved_answer': False}}
    return {"request": request, "simir": simir, "object_mapping": mapping,
            "request_sha256": digest(request), "simir_sha256": digest(simir),
            "solver_execution_verified": False}
