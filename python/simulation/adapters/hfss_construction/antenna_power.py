"""Native antenna source/readback and separate field-integral power channels.

This module uses the caller-owned canonical HFSS session. It never constructs a
Desktop, supplies a missing field, or infers radiation from a power residual.
The initial copper realization is finite volume; skin-depth convergence remains
an external qualification requirement.
"""
from __future__ import annotations

import math
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError('HFSS antenna power: ' + message)


def selected(simir):
    return 'antenna_finite_conductivity' in simir.get('metadata', {})


def exterior_name(simir):
    identifier = simir['metadata']['antenna_finite_conductivity'].get('exterior_material_id')
    require(identifier == 'mat_antenna_exterior_vacuum', 'Explicit exterior vacuum material missing')
    matches = [m for m in simir['materials'] if m['id'] == identifier]
    require(len(matches) == 1 and not matches[0].get('backend_names'), 'Exterior material must be source-defined')
    em = matches[0]['domains']['em']
    for key, expected in (('relative_permittivity', 1.), ('relative_permeability', 1.),
                          ('conductivity', 0.), ('loss_tangent', 0.)):
        require(em[key]['kind'] == 'constant' and em[key]['value'] == expected,
                'Exterior source differs from exact vacuum: ' + key)
    return identifier


def verify_exterior(hfss, simir, region_name):
    """Read raw native attributes and all four scalar exterior properties."""
    from .material_assignment import _native_boolean
    name = exterior_name(simir)
    raw_material = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', region_name, 'Material')
    raw_inside = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', region_name, 'Solve Inside')
    require(str(raw_material).strip('"') == name and _native_boolean(raw_inside),
            'Exterior native assignment or Solve Inside differs')
    raw = list(hfss.omaterial_manager.GetData(name))
    require(raw and raw[0] == 'NAME:' + name, 'Exterior native definition name differs')
    scalars = {}; index = 1
    while index < len(raw):
        item = raw[index]
        if not isinstance(item, str):
            child = list(item)
            require(child and child[0] not in ('NAME:ModifierData', 'NAME:permittivity',
                'NAME:permeability', 'NAME:conductivity', 'NAME:dielectric_loss_tangent'),
                'Exterior has native material modifiers or non-scalar properties')
            index += 1
            continue
        require(item.endswith(':=') and index+1 < len(raw) and item not in scalars,
                'Malformed native exterior definition')
        scalars[item] = raw[index+1]; index += 2
    values = {}
    for key, expected in (('permittivity', 1.), ('permeability', 1.),
                          ('conductivity', 0.), ('dielectric_loss_tangent', 0.)):
        value = scalars.get(key + ':=')
        require(not isinstance(value, bool), 'Exterior property is not scalar: ' + key)
        try:
            values[key] = float(value)
        except (TypeError, ValueError):
            raise ValueError('HFSS antenna power: Missing scalar exterior property: ' + key) from None
        require(values[key] == expected, 'Exterior native value differs from exact vacuum: ' + key)
    return {'verified': True, 'region': region_name, 'source_material_id': name,
        'raw_material': raw_material, 'raw_solve_inside': raw_inside,
        'native_definition_raw': raw, 'native_properties': values}


def assign_exterior(hfss, simir, region_name):
    """Replace the native air-region default with the declared vacuum law."""
    name = exterior_name(simir)
    require(hfss.assign_material(region_name, name) is True, 'Explicit exterior assignment failed')
    return verify_exterior(hfss, simir, region_name)


def export_native_model_images(hfss, built, output_dir):
    """Native CAD views with display-only region exclusion and raw object labels."""
    import time
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    names=sorted(name for values in built['node_object_map'].values() for name in values)
    def observe():
        return [{'object':name,'bounds_model_units':list(hfss.modeler[name].bounding_box),
            'native_material':(hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab',name,'Material')
                if hfss.modeler[name].object_type=='Solid' else None),
            'native_solve_inside':(hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab',name,'Solve Inside')
                if hfss.modeler[name].object_type=='Solid' else None)}
            for name in names]
    images=[];errors=[]
    try:
        before=observe()
    except Exception as exc:
        return {'schema':'metaclaw.hfss-native-geometry-images/1','native_api':'ExportModelImageToFile',
            'images':[],'errors':[{'phase':'before_display','type':type(exc).__name__,'message':str(exc)}],
            'physical_readbacks_unchanged':None,'elapsed_seconds':(time.monotonic_ns()-began)/1e9,
            'visual_inspection_complete':False}
    for orientation in ('isometric','top'):
        path=root/('native-'+orientation+'.jpg')
        try:
            returned=hfss.post.export_model_picture(full_name=str(path),show_axis=True,
                show_grid=False,show_ruler=True,show_region=False,selections=names,
                orientation=orientation,width=1600,height=1000)
            require(Path(str(returned)).resolve()==path.resolve() and path.is_file()
                and 0<path.stat().st_size<=32*1024*1024, 'Native model image unavailable')
            with path.open('rb') as stream:signature=stream.read(3)
            require(signature==b'\xff\xd8\xff','Native export is not a JPEG image')
            images.append({'orientation':orientation,'path':str(path)})
        except Exception as exc:
            errors.append({'orientation':orientation,'type':type(exc).__name__,'message':str(exc)})
    after=observe()
    require(after==before,'Model image export changed physical object readbacks')
    return {'schema':'metaclaw.hfss-native-geometry-images/1','native_api':'ExportModelImageToFile',
        'images':images,'errors':errors,'native_objects':before,'physical_readbacks_unchanged':True,
        'region_visibility_requested':False,'actual_region_visibility_requires_visual_inspection':True,'geometry_modified':False,
        'elapsed_seconds':(time.monotonic_ns()-began)/1e9,'visual_inspection_complete':False}


def source_readback(hfss, project_path):
    """Match actual source getter values to independently serialized source rows."""
    from metaclaw_core.aedt_edit import modal_sources
    from .modal_calibration_ports import property_snapshot
    module = hfss.osolution
    getters = {'registry': (hfss.oboundary, 'GetExcitations'),
        'port_counts': (hfss.oboundary, 'GetPortExcitationCounts'),
        'names': (module, 'GetAllSources'), 'modes': (module, 'GetAllSourceModes'),
        'magnitudes': (module, 'GetAllSourceMagnitudes'), 'phases': (module, 'GetAllSourcePhases'),
        'post_processing': (module, 'GetIncludePortPostProcessing')}
    raw = {'errors': {}}
    for key, (owner, method) in getters.items():
        value = getattr(owner, method)()
        raw[key] = property_snapshot(value if key == 'post_processing' else list(value))
    observation = {'schema': 'metaclaw.native-modal-source-observation/2', 'getters': raw,
        'keyed_scaling': [{'port': 'P1', 'queried_index': None,
                           'raw': property_snapshot(list(module.GetExcitationScaling('P1'))), 'error': None}],
        'saved_blocks': modal_sources.capture_saved_blocks(Path(project_path).read_bytes(), 'HFSSDesign1')}
    validation = modal_sources.validate_observation(observation, ['P1:1'], {'P1:1': 'Lumped Port'}, 0)
    return {'verified': True, 'incident_power_w': 1., 'phase_deg': 0.,
        'include_port_post_processing': False, 'observation': observation, 'validation': validation}


def verify(hfss, simir, built, project_path, *, phase):
    """Verify every copper assignment and saved/live source before any solve."""
    from .material_assignment import antenna_finite_volume_policy
    bindings = antenna_finite_volume_policy(simir)
    require(bindings, 'Finite copper source contract missing')
    request = simir['metadata']['canonical_design']['request']
    selected_ids = set(request['candidate']['conductor_ids'])
    physical = [c for c in request['scene']['conductors'] if c['role'] == 'fixed' or c['id'] in selected_ids]
    require(all(c.get('constitutive_model') == 'finite_conductivity' for c in physical),
            'Core power output refuses mixed ideal PEC physical conductors')
    receipts = built.get('literal_material_assignments', [])
    model = simir['metadata']['antenna_finite_conductivity']['representation']
    require(model in ('volume', 'surface_impedance'), 'Unknown finite conductor representation')
    expected_inside = model == 'volume'
    expected_policy = 'antenna_explicit_finite_volume' if expected_inside else 'antenna_explicit_surface_impedance'
    from . import antenna_conductor_union
    union_plan = antenna_conductor_union.plan(simir)
    union_map = antenna_conductor_union.member_map(union_plan)
    union_readback = (antenna_conductor_union.verify_native(hfss, simir, built.get('antenna_conductor_union'), phase=phase)
                      if union_plan else None)
    observations = []
    for node, binding in bindings.items():
        names = built['node_object_map'][node]
        require(len(names) == 1, 'Copper node must remain one finite solid')
        name = names[0]
        matches = [r for r in receipts if r.get('assignment') == name]
        require(len(matches) == 1, 'Copper native assignment receipt missing')
        receipt = matches[0]
        require(receipt.get('finite_volume_binding') == bindings[union_map.get(node, node)]
                and receipt.get('policy') == expected_policy
                and receipt.get('solve_inside') is expected_inside and receipt.get('verified') is True,
                'Copper volume was excluded or material readback differs')
        obj = hfss.modeler[name]
        require(obj.object_type == 'Solid', 'Copper is not a solid')
        raw_inside = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', name, 'Solve Inside')
        from .material_assignment import _native_boolean
        require(_native_boolean(raw_inside) is expected_inside, 'Native copper Solve Inside differs from its declared model')
        observations.append({'node': node, 'object': name, 'source_conductor': binding['canonical_object_id'],
                             'raw_solve_inside': raw_inside, 'bounds_model_units': list(obj.bounding_box),
                             'source_sigma_s_per_m': float(receipt['source_conductivity_s_per_m']),
                             'native_sigma_s_per_m': float(receipt['native_conductivity_s_per_m'])})
    from .antenna_evidence import material_scalars
    material_observations = []
    source_materials = {m['id']:m for m in request['scene']['materials']}
    declared = {f'dielectric_{i}': row for i,row in enumerate(request['scene']['dielectrics'])}
    declared.update({f'conductor_{i}':row for i,row in enumerate(request['scene']['conductors'])
                     if row['role'] == 'fixed' or row['id'] in selected_ids})
    for node, physical_row in declared.items():
        name = built['node_object_map'][node][0]
        raw_material = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', name, 'Material')
        native_name = str(raw_material).strip('"')
        raw_definition = list(hfss.omaterial_manager.GetData(native_name))
        properties = material_scalars(raw_definition, native_name)
        source = source_materials[physical_row['material_id']]
        expected = {'permittivity':source['epsilon_r'], 'permeability':source['mu_r'],
            'conductivity':source['loss'].get('sigma_s_m',0.),
            'dielectric_loss_tangent':source['loss'].get('tan_delta',0.)}
        require(properties == expected, 'Native complete material law differs: ' + name)
        material_observations.append({'object':name,'raw_material':raw_material,
            'native_definition_raw':raw_definition,'native_properties':properties})
    return {'schema': 'metaclaw.hfss-antenna-power-readback/1', 'verified': True, 'phase': phase,
            'conductor_representation': model, 'copper': observations,
            'material_laws': material_observations, 'conductor_union': union_readback,
            'surface_model': None if expected_inside else 'native material-derived finite-conductivity impedance on unchanged solid surfaces; smooth half-space approximation',
            'exterior': verify_exterior(hfss, simir, built['open_region_boundaries'][0]['region_object_name']),
            'source': source_readback(hfss, project_path), 'conductor_approximation_qualified': False}


def scalar_integral(hfss, *, quantity, object_name, surface, solution, frequency_hz, destination, component=None):
    """Retain native CalculatorWrite output; reject missing/nonfinite payloads.

    Poynting already contains the 1/2 peak-phasor prefactor in AEDT v242.
    VolumeLossDensity includes the actual material constitutive losses.
    """
    path = Path(destination)
    require(not path.exists(), 'Field-integral target already exists')
    calc = hfss.odesign.GetModule('FieldsReporter')
    operations = [('CalcStack', ('clear',)), ('EnterQty', (quantity,))]
    if component is not None:
        require(surface and quantity == 'Poynting' and type(component) is int and component in (0,1,2),
                'Cartesian flux requires a declared surface/component')
        operations += [('CalcOp', ('Real',)), ('CalcOp', (('ScalarX','ScalarY','ScalarZ')[component],)),
                       ('EnterSurf', (object_name,)), ('CalcOp', ('SurfaceValue',))]
    elif surface and quantity == 'Poynting':
        # Same native calculator operations as PyAEDT1.0.1's power_flow recipe.
        operations += [('CalcOp', ('Real',)), ('CalcOp', ('Normal',)), ('CalcOp', ('Dot',)),
                       ('EnterSurf', (object_name,)), ('CalcOp', ('SurfaceValue',))]
    elif surface:
        require(quantity == 'SurfaceLossDensity', 'Unknown native scalar surface quantity')
        operations.append(('EnterSurf', (object_name,)))
    else:
        operations.append(('EnterVol', (object_name,)))
    operations.append(('CalcOp', ('Integrate',)))
    for method, arguments in operations:
        getattr(calc, method)(*arguments)
    intrinsics = ['Freq:=', format(frequency_hz, '.17g') + 'Hz', 'Phase:=', '0deg']
    calc.CalculatorWrite(str(path), ['Solution:=', solution], intrinsics)
    calc.CalcStack('clear')
    require(path.is_file() and 0 < path.stat().st_size <= 1024*1024, 'Native field integral file missing or oversized')
    lines = [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    require(lines and re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?', lines[-1]),
            'Native field integral is not an explicit real scalar')
    value = float(lines[-1])
    require(math.isfinite(value), 'Native field integral is nonfinite')
    return {'quantity': quantity, 'object': object_name, 'surface': surface,
        'cartesian_component':component,
        'value_w': value, 'frequency_hz': frequency_hz, 'solution': solution,
        'operations': [[method, list(arguments)] for method, arguments in operations],
        'intrinsics': intrinsics, 'raw_path': str(path)}


def outer_face_integrals(hfss, *, region, bounds, solution, frequency_hz, root, prefix=''):
    """Diagnose signed outer-box flux using six explicit Cartesian normals.

    Named face selections add no geometry or physics. The old whole-object
    SurfaceNormal integral is retained separately: the native outer box has
    measurable per-face outward flux which its whole-object expression loses.
    ``prefix`` only distinguishes raw files when several frequencies share
    one directory; the default single-frequency layout is unchanged.
    """
    native_ids = [int(value) for value in hfss.oeditor.GetFaceIDs(region)]
    faces = hfss.modeler[region].faces
    require(len(native_ids) == len(faces) == 6 and {f.id for f in faces} == set(native_ids),
            'Outer radiation region must have six actual box faces')
    rows = []; seen = set()
    original_objects = sorted(hfss.modeler.object_names)
    for face in faces:
        positions = [list(v.position) for v in face.vertices]
        require(len(positions) == 4 and all(len(p) == 3 and all(math.isfinite(v) for v in p) for p in positions),
                'Radiation face native vertex coordinates differ')
        matches = [(axis,side) for axis in range(3) for side in (0,1)
            if all(abs(p[axis]-bounds[axis+3*side]) <= 1e-8 for p in positions)]
        require(len(matches) == 1 and matches[0] not in seen, 'Ambiguous or repeated outer box face')
        axis, side = matches[0]; seen.add(matches[0]); sign = 2*side-1
        name = 'MC_OuterFlux_'+str(axis)+'_'+str(side)
        require(name not in [row.name for row in hfss.modeler.user_lists], 'Radiation face list already exists')
        selection = hfss.modeler.create_face_list([face.id],name=name)
        require(selection and selection.name == name, 'Native face selection creation failed')
        common = dict(quantity='Poynting',object_name=name,surface=True,solution=solution,frequency_hz=frequency_hz)
        try:
            cartesian = scalar_integral(hfss,**common,component=axis,destination=root/(prefix+name+'-cartesian.fld'))
            normal = scalar_integral(hfss,**common,destination=root/(prefix+name+'-native-normal.fld'))
        finally:
            require(selection.delete() is True, 'Diagnostic face selection could not be removed')
        rows.append({'native_face_id':face.id,'native_vertex_positions_model_units':positions,
            'native_center_model_units':list(face.center),'wrapper_outward_normal':list(face.normal),
            'outward_cartesian_axis':axis,'outward_cartesian_sign':sign,'selection':name,
            'cartesian_integral':cartesian,'native_normal_integral':normal,
            'signed_outward_power_w':sign*cartesian['value_w']})
    require(sorted(hfss.modeler.object_names) == original_objects, 'Flux diagnostic changed geometry objects')
    return {'faces':rows,'signed_cartesian_sum_w':sum(r['signed_outward_power_w'] for r in rows),
        'native_normal_sum_w':sum(r['native_normal_integral']['value_w'] for r in rows),
        'geometry_modified':False,'qualified':False}


def selected_frequencies(request, rf):
    """Exact native RF indices the power export integrates.

    Without ``hfss_numerics.power_frequencies_hz`` every native RF sample is
    integrated (the existing default). With it, only the declared anchors are,
    each matched to exactly one native sample; nothing is interpolated and a
    declared anchor roster is never inferred from the array size.
    """
    anchors = request.get('hfss_numerics', {}).get('power_frequencies_hz')
    roster = list(rf['frequencies_hz'])
    if anchors is None:
        return None, list(enumerate(roster))
    from .antenna_flux_surfaces import anchor_indices
    indices = anchor_indices(roster, anchors)
    return list(anchors), [(index, roster[index]) for index in indices]


def export(hfss, simir, built, rf, output_dir, *, source, backend=None):
    """Export measured radiation, copper and dielectric field integrals separately.

    Each selected frequency is integrated independently per physical owner,
    with that frequency's own native S11 for accepted power. The default
    (no declared anchors) keeps the full native RF roster and the scalar
    closed-box record; declared anchors produce one closed-box record per
    anchor inside a separate versioned container.
    """
    require(selected(simir) and source.get('verified') is True, 'Verified finite-copper source required')
    request = simir['metadata']['canonical_design']['request']
    scene = request['scene']
    anchors, selected_rf = selected_frequencies(request, rf)
    boundary = built.get('open_region_boundaries', [])
    require(len(boundary) == 1 and boundary[0].get('readback_verified') is True
            and boundary[0].get('native_boundary_type') == 'Radiation', 'One measured radiation exterior required')
    region = boundary[0]['region_object_name']
    names = built['node_object_map']
    from .antenna_conductor_union import unique_copper_names
    copper = unique_copper_names(simir, built)
    dielectric = [names[f'dielectric_{i}'][0] for i in range(len(scene['dielectrics']))]
    require(copper and dielectric, 'Core coupon requires explicit copper and dielectric integrals')
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    channels = {key: [] for key in ('incident_power_w', 'accepted_power_w', 'radiated_power_w', 'copper_loss_w', 'dielectric_loss_w')}
    surface_copper = simir['metadata']['antenna_finite_conductivity']['representation'] == 'surface_impedance'
    integrals = []; flux_diagnostics = []
    for index, frequency in selected_rf:
        power = source['incident_power_w']
        require(type(power) in (float, int) and power > 0, 'Native incident source power is invalid')
        channels['incident_power_w'].append(power)
        # Accepted power uses this frequency's own native S11 sample by RF index.
        channels['accepted_power_w'].append(power*(1-abs(complex(*rf['s11'][index]))**2))
        for key, objects, surface, quantity in (
                ('radiated_power_w', [region], True, 'Poynting'),
                ('copper_loss_w', copper, surface_copper, 'SurfaceLossDensity' if surface_copper else 'VolumeLossDensity'),
                ('dielectric_loss_w', dielectric, False, 'VolumeLossDensity')):
            total = 0.
            for object_index, name in enumerate(objects):
                record = scalar_integral(hfss, quantity=quantity, object_name=name, surface=surface,
                    solution=rf['solution'], frequency_hz=frequency,
                    destination=root/f'{index:03d}-{key}-{object_index:03d}.fld')
                integrals.append(record); total += record['value_w']
            require(total >= -1e-12, 'Negative passive native power: ' + key)
            channels[key].append(total)
        diagnostic = outer_face_integrals(hfss,region=region,bounds=boundary[0]['region_bounding_box'],
            solution=rf['solution'],frequency_hz=frequency,root=root,prefix='' if anchors is None else f'{index:03d}-')
        diagnostic['whole_region_normal_integral_w'] = channels['radiated_power_w'][-1]
        # The actual six face integrals determine radiation, never a balance
        # remainder. Retain the obsolete aggregate for discrepancy inspection.
        radiation = diagnostic['signed_cartesian_sum_w']
        require(math.isfinite(radiation) and radiation >= -1e-12,
                'Invalid outward Cartesian radiation integral')
        channels['radiated_power_w'][-1] = radiation
        flux_diagnostics.append(diagnostic)
        integrals.extend(item[k] for item in diagnostic['faces'] for k in ('cartesian_integral','native_normal_integral'))
    closed_flux=None; anchored_flux=None
    if request.get('hfss_numerics',{}).get('radiation_flux_box'):
        from . import antenna_flux_surfaces
        require(backend is not None,'Production interior flux requires the ordinary evidence writer')
        if anchors is None:
            closed_flux=antenna_flux_surfaces.export_production(hfss,simir,built,rf,root.parent/'closed-vacuum-flux',backend)
            radiation=closed_flux['radiated_power_w']
            require(math.isfinite(radiation) and radiation>=-1e-12,'Invalid measured interior radiation power')
            channels['radiated_power_w']=[radiation]
        else:
            # One complete native closed-box export per declared anchor. The
            # legacy scalar record is not reused; the container is versioned.
            anchored_flux=antenna_flux_surfaces.export_production_anchors(hfss,simir,built,rf,anchors,
                root.parent/'closed-vacuum-flux',backend)
            require(anchored_flux['frequencies_hz']==anchors and anchored_flux['rf_indices']==[i for i,_ in selected_rf]
                    and [a['frequency_hz'] for a in anchored_flux['anchors']]==anchors,
                    'Anchored interior flux does not cover the declared anchors in order')
            radiation=[a['radiated_power_w'] for a in anchored_flux['anchors']]
            require(all(math.isfinite(r) and r>=-1e-12 for r in radiation),'Invalid measured interior radiation power')
            channels['radiated_power_w']=radiation
    channels.update(prad_over_pinc=[v/p for v,p in zip(channels['radiated_power_w'],channels['incident_power_w'])],
        pcu_over_pinc=[v/p for v,p in zip(channels['copper_loss_w'],channels['incident_power_w'])],
        pdiel_over_pinc=[v/p for v,p in zip(channels['dielectric_loss_w'],channels['incident_power_w'])])
    selected_s11 = [rf['s11'][index] for index, _ in selected_rf]
    residual = [abs(1-abs(complex(*s))**2-r-c-d) for s,r,c,d in
                zip(selected_s11,channels['prad_over_pinc'],channels['pcu_over_pinc'],channels['pdiel_over_pinc'])]
    normalization = simir.get('metadata', {}).get('antenna_source_normalization')
    physical = None
    if normalization:
        require(normalization['native_incident_power_w'] == source['incident_power_w'],
                'Source normalization differs from native incident power readback')
        scale = normalization['physical_incident_power_w']/source['incident_power_w']
        physical = {key: [value*scale for value in channels[key]] for key in
                    ('incident_power_w', 'accepted_power_w', 'radiated_power_w', 'copper_loss_w', 'dielectric_loss_w')}
    interior = closed_flux if closed_flux is not None else anchored_flux
    return {'schema': 'metaclaw.hfss-antenna-power/1', 'frequencies_hz': [f for _, f in selected_rf],'solution':rf['solution'],
        'rf_frequencies_hz': list(rf['frequencies_hz']), 'rf_indices': [i for i, _ in selected_rf],
        'power_frequency_selection': 'all_native_rf_samples' if anchors is None else 'explicit_power_frequencies_hz',
        **channels, 'power_balance_residual_over_pinc': residual, 'native_integrals': integrals,
        'radiation_extraction_method':('closed_vacuum_box_sampled_complex_e_cross_h_v1' if interior
            else 'sum_of_six_outward_cartesian_face_integrals'),
        'closed_vacuum_flux':closed_flux,
        'closed_vacuum_flux_anchors':anchored_flux,
        'native_files':interior['native_files'] if interior else [],
        'outer_face_flux_diagnostics':flux_diagnostics,
        'outer_boundary_surface':{'object':region,'bounds_model_units':boundary[0]['region_bounding_box'],
            'type':'source-declared vacuum exterior boundary; retained extraction diagnostic'},
        'source_readback': source, 'phasor': 'exp(+jwt)', 'amplitude_convention': 'peak',
        'source_normalization': normalization, 'physical_source_powers': physical,
        'conductor_representation': 'surface_impedance' if surface_copper else 'volume',
        'accepted_power_method': 'native source incident power times (1-abs(native S11)^2)',
        'radiation_surface': ({'bounds_m':interior['box']['bounds_m'],'id':interior['box']['id'],
            'type':'explicit closed vacuum box strictly between physical bodies and exterior'} if interior else
            {'object': region, 'bounds_model_units': boundary[0]['region_bounding_box'],
             'type': 'source-declared vacuum exterior boundary; no PML absorption surrogate'}),
        'scientific_qualification': False}
