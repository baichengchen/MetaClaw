"""Closed coupon vacuum mesh control, before saved/fresh-reopen verification.

No mesh generation, Analyze, Desktop creation or resource reconfiguration.
"""
from .finite_dielectric_solve import validate_source
from .mesh_operations import assign_length, verify_saved_mesh
from .setups import verify_saved_setups


def apply_control(hfss, simir, request, build, output, helper):
    reference = validate_source(simir, request)
    if reference['request']['refinement'] not in ('fine_vacuum','fine_vacuum_intermediate'):
        raise ValueError('Region control requires exact fine_vacuum request')
    operations = build['mesh_refinements']
    if (len(operations) != 1 or operations[0]['assignment_names'] != ['cell_0_0']
            or operations[0]['maximum_elements'] is not None
            or operations[0]['inside_selection'] is not True):
        raise ValueError('Region control requires the existing single PLA volume operation')
    from .quantities import quantities_equal
    if not quantities_equal('0.15mm', operations[0]['maximum_length'], dimension='length'):
        raise ValueError('Region control cannot alter the fine13 PLA length')
    if hfss.oeditor.GetModelUnits() != 'mm':
        raise ValueError('Region control requires millimetre model units')
    region_length=format(reference['mesh']['region_max_edge_mm'],'.12g')+'mm'
    spec = {'name':'reference_vacuum_length', 'maximum_length_expr':region_length,
            'inside_selection':True, 'maximum_elements':None}
    receipt = assign_length(hfss, spec, ['Region'])
    operations.append({'name':spec['name'],'target_node':'domain','assignment_name':'Region',
        'assignment_names':['Region'],'maximum_length':region_length,
        'maximum_length_parameterized':False,'maximum_elements':None,'inside_selection':True,
        'requires_pre_union_named_selection':False,'named_selection':None,
        'immediate_readback':receipt['immediate_readback']})
    build['native_mesh_readback'] = helper.native_length_mesh_readback(hfss, operations,
        build['pre_union_mesh_selections'], native_module=hfss.odesign.GetModule('MeshSetup'))
    build['native_mesh_readback']['readback_stage']='after_region_control_before_final_save'
    if hfss.save_project(str(output)) is not True:
        raise RuntimeError('Region control did not save')
    build['saved_mesh_verification'] = verify_saved_mesh(output, operations, build['native_mesh_readback'])
    build['saved_setup_verification'] = verify_saved_setups(output, build['setups'])
    from .batch_worker import sha
    build.update(output_sha256=sha(output), output_bytes=output.stat().st_size)
    if any(build[k]['sha256'] != build['output_sha256'] for k in ('saved_mesh_verification','saved_setup_verification')):
        raise RuntimeError('Region control save changed during native property verification')
    return {'source_bound':True,'native_assignment_verified':True,'saved_properties_verified':True,
        'fresh_reopen_required':True,'mesh_generated':False,'solve_performed':False}


def verify_conditioned_save(hfss, reference, build, output):
    """Recheck the exact conditioned bytes and live assignment before Analyze."""
    from .finite_dielectric_contract import validate_reference
    from .mesh_operations import verify_reopened_mesh
    validate_reference(reference)
    if reference['request']['refinement'] not in ('fine_vacuum','fine_vacuum_intermediate') or not isinstance(build,dict):
        raise ValueError('Conditioned Region proof requires its bound construction records')
    operations=build.get('mesh_refinements',[])
    if len(operations)!=2:
        raise ValueError('Conditioned Region proof requires exactly two operations')
    from .quantities import quantities_equal
    for op,target,length in zip(operations,('cell_0_0','Region'),('0.15mm',format(reference['mesh']['region_max_edge_mm'],'.12g')+'mm')):
        if (op.get('assignment_names')!=[target] or op.get('inside_selection') is not True
                or op.get('maximum_elements') is not None
                or not quantities_equal(length,op.get('maximum_length',''),dimension='length')):
            raise ValueError('Conditioned mesh record differs from exact PLA/Region controls')
    if operations[1].get('name')!='reference_vacuum_length':
        raise ValueError('Conditioned Region operation identity changed')
    mesh=verify_saved_mesh(output,operations,build['native_mesh_readback'])
    setup=verify_saved_setups(output,build['setups'])
    live=verify_reopened_mesh(hfss.oproject,build['native_mesh_readback'])
    from .batch_worker import sha
    identity=sha(output)
    if mesh['sha256']!=identity or setup['sha256']!=identity:
        raise RuntimeError('Conditioned project changed during mesh/setup verification')
    return {'stage':'after_source_vacuum_save_before_analyze','mesh':mesh,'setup':setup,
        'live_assignment':live,'verified':True,'solve_performed':False}
