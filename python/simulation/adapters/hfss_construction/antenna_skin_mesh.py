"""Explicit native copper skin seeding in an already owned construction session.

The requested depth is the total of 2--5 geometrically graded layers. It is
not an achieved mesh spacing or numerical-error bound. Native saved settings,
face assignments and fresh reopened material/face readbacks are separate from
the solver's mesh-quality evidence and copper-loss convergence.
"""
from __future__ import annotations

import math

from .mesh_operations import _ids, _names, _same_length
from .material_assignment import _native_boolean


def plan(simir):
    metadata = simir.get('metadata', {})
    request = metadata.get('canonical_design', {}).get('request', {})
    controls = request.get('hfss_numerics', {})
    if 'copper_skin_depth_m' not in controls:
        return []
    # The native worker intentionally contains construction helpers, not the
    # host compiler package. Recheck only the source-bound skin contract here.
    required={'copper_skin_depth_m','copper_skin_layers','copper_skin_surface_length_m'}
    if not required<=set(controls) or controls.get('conductor_model','volume')!='volume':
        raise ValueError('Copper skin mesh requires all controls and finite volume')
    if type(controls['copper_skin_layers']) is not int or not 2<=controls['copper_skin_layers']<=5:
        raise ValueError('Copper skin mesh requires 2 through 5 graded layers')
    if any(type(controls[k]) not in (int,float) or not math.isfinite(controls[k]) or controls[k]<=0
           for k in ('copper_skin_depth_m','copper_skin_surface_length_m')):
        raise ValueError('Copper skin mesh lengths must be finite and positive')
    binding = metadata.get('antenna_finite_conductivity', {})
    if binding.get('representation') != 'volume' or not binding.get('objects'):
        raise ValueError('Skin seeding requires explicit finite copper volume objects')
    depth, layers = controls['copper_skin_depth_m'], controls['copper_skin_layers']
    grouping=controls.get('copper_skin_operation_grouping','per_conductor')
    if grouping not in ('per_conductor','per_face'):
        raise ValueError('Unknown copper skin operation grouping')
    from .antenna_conductor_union import plan as union_plan, member_map
    unions = member_map(union_plan(simir))
    result = []
    for item in binding['objects']:
        if item['node_id'] in unions and unions[item['node_id']] != item['node_id']: continue
        if item.get('model', 'volume') != 'volume':
            raise ValueError('Skin seeding cannot modify a surface conductor model')
        result.append({'name': 'MC_CopperSkin_' + item['node_id'], 'node_id': item['node_id'],
            'total_depth_m': depth, 'layers': layers,
            'operation_grouping':grouping, 'united_conductor': item['node_id'] in unions,
            'depth_expr': format(depth * 1000, '.17g') + 'mm',
            'surface_length_expr': format(controls['copper_skin_surface_length_m'] * 1000, '.17g') + 'mm',
            'requested_first_layer_m': depth / (2 ** layers - 1),
            'layer_spacing': 'requested geometric progression with ratio 2; achieved spacing unverified'})
    _names([row['name'] for row in result], 'Skin mesh operation names')
    return result


def operation_args(spec, faces):
    ids = [int(value) for value in _ids(faces)]
    return ['NAME:' + spec['name'], 'Type:=', 'SkinDepthBased', 'Enabled:=', True,
            'Faces:=', ids, 'RestrictElem:=', False, 'NumMaxElem:=', '1000',
            'SkinDepth:=', spec['depth_expr'], 'SurfTriMaxLength:=', spec['surface_length_expr'],
            'NumLayers:=', str(spec['layers'])]


def _object_readback(editor, name, expected_material, *, united=False):
    material = editor.GetPropertyValue('Geometry3DAttributeTab', name, 'Material')
    inside = editor.GetPropertyValue('Geometry3DAttributeTab', name, 'Solve Inside')
    if not isinstance(material, str) or material.strip('"').casefold() != expected_material.casefold():
        raise RuntimeError('Skin mesh copper material readback differs')
    if _native_boolean(inside) is not True:
        raise RuntimeError('Skin mesh requires native Solve Inside true')
    faces = _ids(editor.GetFaceIDs(name))
    if (len(faces) < 6 if united else len(faces) != 6):
        raise RuntimeError('Antenna copper skin mesh native exterior face roster differs')
    object_id = _ids([editor.GetObjectIDByName(name)])[0]
    return {'object_id': object_id, 'face_id_tokens': faces,
            'raw_material': material, 'raw_solve_inside': inside}


def apply(hfss, simir, node_object_map, material_records, *, union_readback=None):
    specs = plan(simir)
    if not specs:
        return None
    if any(spec.get('united_conductor') for spec in specs):
        from .antenna_conductor_union import verify_native
        verify_native(hfss, simir, union_readback, phase='before_skin_mesh')
    module, editor = hfss.odesign.GetModule('MeshSetup'), hfss.modeler.oeditor
    before = _names(module.GetOperationNames('Skin Depth Based'), 'Native skin operation inventory')
    if before:
        raise RuntimeError('Skin construction requires an empty native skin-operation inventory')
    rows = []
    for spec in specs:
        names = _names(node_object_map.get(spec['node_id']), 'Skin target objects')
        if len(names) != 1:
            raise RuntimeError('Skin mesh requires one exact box object per copper body')
        name = names[0]
        receipts = [row for row in material_records if row.get('assignment') == name]
        if len(receipts) != 1 or receipts[0].get('solve_inside') is not True:
            raise RuntimeError('Skin mesh finite-volume material receipt is missing')
        material = receipts[0]['native_name']
        readback = _object_readback(editor, name, material, united=spec.get('united_conductor', False))
        groups=([[face] for face in sorted(readback['face_id_tokens'],key=int)]
                if spec['operation_grouping']=='per_face' else [readback['face_id_tokens']])
        for index,faces in enumerate(groups):
            operation=dict(spec,name=spec['name']+('_face'+str(index) if len(groups)>1 else ''))
            args = operation_args(operation, faces)
            module.AssignSkinDepthOp(args)  # The documented native API returns None.
            actual = _ids(module.GetMeshOpAssignment(operation['name']))
            if set(actual) != set(faces):
                raise RuntimeError('Native skin mesh face assignment differs')
            rows.append({**operation, 'object_name': name, 'material_name': material, **readback,
                         'target_face_id_tokens':faces,'native_arguments': args, 'native_assignment_id_tokens': actual})
    after = _names(module.GetOperationNames('Skin Depth Based'), 'Native skin operation inventory')
    if set(after) != {row['name'] for row in rows}:
        raise RuntimeError('Native skin operation inventory differs')
    return {'schema': 'metaclaw.hfss-antenna-skin-mesh/1', 'operations': rows,
            'native_assignment_verified': True, 'properties_verified': False,
            'achieved_layer_spacing_verified': False, 'convergence_qualified': False,
            'limitation': 'Requested graded seeding does not establish achieved layers, mesh quality or copper-loss convergence'}


def verify_saved(parsed, records):
    from .quantities import integer_equal
    checked = []
    for row in records:
        actual = parsed[row['name']]
        expected = {'Type': 'SkinDepthBased', 'Enabled': 'true', 'RestrictElem': 'false',
                    'NumMaxElem': '1000', 'NumLayers': str(row['layers'])}
        if (any(not integer_equal(value, actual.get(key)) if key in {'NumMaxElem', 'NumLayers'} else actual.get(key) != value
                for key, value in expected.items())
            or not _same_length(actual.get('SkinDepth'), row['depth_expr'])
            or not _same_length(actual.get('SurfTriMaxLength'), row['surface_length_expr'])):
            raise RuntimeError('Saved skin mesh properties differ for ' + row['name'])
        if ('Objects' in actual or 'Edges' in actual
            or set(_ids(actual.get('Faces'))) != set(_ids(row['native_assignment_id_tokens']))):
            raise RuntimeError('Saved skin mesh face assignment differs')
        checked.append({'name': row['name'], 'saved_props': actual, 'verified': True})
    return checked


def verify_reopened(hfss, receipt):
    rows = receipt['operations']
    module, editor = hfss.odesign.GetModule('MeshSetup'), hfss.modeler.oeditor
    names = _names(module.GetOperationNames('Skin Depth Based'), 'Reopened skin mesh inventory')
    if set(names) != {row['name'] for row in rows}:
        raise RuntimeError('Reopened skin mesh inventory differs')
    result = []
    for row in rows:
        observed = _object_readback(editor, row['object_name'], row['material_name'], united=row.get('united_conductor',False))
        ids = _ids(module.GetMeshOpAssignment(row['name']))
        if (observed['object_id'] != row['object_id']
            or set(observed['face_id_tokens']) != set(row['face_id_tokens'])
            or set(ids) != set(row['native_assignment_id_tokens'])
            or set(ids) != set(row.get('target_face_id_tokens',observed['face_id_tokens']))):
            raise RuntimeError('Reopened skin mesh object/face assignments differ')
        result.append({'name': row['name'], **observed, 'native_assignment_id_tokens': ids})
    for name in {row['object_name'] for row in rows}:
        selected=[row for row in rows if row['object_name']==name]
        assigned=[face for row in selected for face in row['native_assignment_id_tokens']]
        if len(assigned)!=len(set(assigned)) or set(assigned)!=set(selected[0]['face_id_tokens']):
            raise RuntimeError('Reopened skin mesh must cover each conductor face exactly once')
    return {'verified': True, 'scope': 'fresh_native_skin_faces_and_finite_volume_material',
            'operations': result, 'achieved_layer_spacing_verified': False,
            'convergence_qualified': False}


def export_copper_volume_mesh(hfss, simir, built, output_dir, backend, *, mesh_state='retained_adapted_solution'):
    """Export actual computed volume mesh; absence is a retained diagnostic."""
    from pathlib import Path
    import time
    from .units import read_native_length_unit
    root=Path(output_dir);root.mkdir(exist_ok=False);began=time.monotonic_ns()
    record={'schema':'metaclaw.hfss-copper-volume-mesh-observation/1','native_files':[],
        'qualified':False,'achieved_layer_spacing_verified':False,'geometry_modified':False,
        'native_api':'CreateFieldPlot Mesh Volume; ExportFieldPlot','errors':[],
        'observed_mesh_state':mesh_state,
        'selector_does_not_establish_mesh_state':True}
    plot=None;module=None
    try:
        binding=simir['metadata']['antenna_finite_conductivity']
        if binding['representation']!='volume':raise ValueError('Computed copper volume mesh requires volume conductivity')
        from .antenna_conductor_union import unique_copper_names
        names=sorted(unique_copper_names(simir,built))
        record['native_objects']=names;record['model_length_unit_readback']=read_native_length_unit(hfss.modeler)
        if mesh_state not in ('retained_adapted_solution','generated_initial_without_fields'):
            raise ValueError('Unknown explicit mesh observation state')
        record['solution']='study_design : LastAdaptive';record['frequency_hz']=60e9
        # The public create_fieldplot_volume wrapper tiles/closes Desktop
        # windows even for nongraphical sessions. Build its documented native
        # arguments without that wrapper, then call only FieldsReporter APIs.
        from ansys.aedt.core.visualization.post.field_data import FieldPlot
        from types import SimpleNamespace
        module=hfss.odesign.GetModule('FieldsReporter')
        name='MC_ComputedCopperVolumeMesh'
        if name in hfss.post.field_plot_names:raise ValueError('Owned temporary mesh plot already exists')
        plot=FieldPlot(SimpleNamespace(ofieldsreporter=module),objects=names,quantity='Mesh',
            solution=record['solution'],intrinsics={'Freq':'60GHz','Phase':'0deg'})
        plot.name=name;plot.plot_folder=name
        record['native_create_arguments']=plot.surfacePlotInstruction
        module.CreateFieldPlot(record['native_create_arguments'],'Field')
        path=(root/'computed-copper-volume-mesh.aedtplt').resolve()
        module.ExportFieldPlot(name,False,str(path))
        path=path.resolve(strict=True)
        if path.parent!=root.resolve() or path.suffix!='.aedtplt' or not 0<path.stat().st_size<=512*1024*1024:
            raise ValueError('Native volume mesh export is absent, escaped or exceeds the diagnostic budget')
        record['native_files'].append(str(path));record['mesh_export_observed']=True
        record['limitation']='AEDTPLT mesh semantics and coordinate units require independent replay; model unit alone is not a verified export-unit label'
    except Exception as exc:
        record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
    finally:
        if plot:
            try:
                record['temporary_plot_removed']=module.DeleteFieldPlot([plot.name]) is not False
                if not record['temporary_plot_removed']:raise ValueError('Temporary volume mesh plot deletion failed')
            except Exception as exc:record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
        path=root/'copper-volume-mesh.yaml';record['native_files'].append(str(path))
        record['elapsed_seconds']=(time.monotonic_ns()-began)/1e9
        backend.write_json_create_once(path,record)
    return record
