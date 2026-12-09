"""Closed coax-coupon native interoperability; numerical reference stays in Rust.

The caller owns SimIR binding, Desktop/license/process/resource gates and cleanup.
This helper never launches, solves, substitutes data, or evaluates field integrals.
It retains raw native fields and calculator observations for Rust qualification.
"""
from __future__ import annotations

import math
from pathlib import Path

PROFILE = 'finite_copper_coax_coupling_v1'
DUAL_PROFILE = 'finite_copper_coax_dual_sweep_v1'
DUAL_P2_PROFILE = 'finite_copper_coax_dual_second_order_v1'
CURVED_PROFILE = 'finite_copper_coax_curved_second_order_v1'
LF_PROFILE = 'finite_copper_coax_lf_loss_convergence_v1'
DUAL_POLICY = 'graded_surface_dual_sweep_v1'
SCHEMA = 'metaclaw.coax-coupling-coupon/3'
RESUME_ACTION = 'resume_unchanged_partial_dual_sweep'
RESUME_KEYS = ('action','source_run_root','original_native_run_id','host_reconciliation_receipt')


def dual(simir):
    return simir.get('metadata', {}).get('coax_coupling', {}).get('numerical_policy', {}).get('kind') == DUAL_POLICY


def is_profile(profile):
    return profile in (PROFILE, DUAL_PROFILE, DUAL_P2_PROFILE, CURVED_PROFILE, LF_PROFILE, 'finite_copper_coax_ports_only_v2')


def dual_hints():
    return {'kind': DUAL_POLICY, 'interpolation_tolerance_percent': .1, 'maximum_basis_solutions': 16}


def second_order_hints():
    return {'kind':'coax_second_order_strict_delta_v1','native_basis_order':2,'maximum_delta_s':1e-5,
        'native_port_accuracy_percent':.25}


def curved_surface_hints(index):
    require(type(index)is int and index in (0,1,2),'Exact bounded curved mesh level required')
    return dict(kind='global_curvilinear_surface_controls_v1',curvilinear=True,dynamic_surface_resolution=False,
        surface_deviation=dict(value=[.39,.195,.0975][index],unit='um'),
        normal_deviation=dict(value=[3.,2.,1.5][index],unit='deg'),aspect_ratio=10.,
        method='Auto',flex_mesh=False,fallback=True,phi=True,auto_model_resolution=True)


def second_order_setup_properties(simir):
    if 'numerical_accuracy' not in simir.get('metadata',{}).get('coax_coupling',{}):return {}
    p=plan(simir)
    require(p['accepted'] and p['profile'] in (DUAL_P2_PROFILE,CURVED_PROFILE,LF_PROFILE),'Exact closed second-order source required for native port accuracy')
    return {'PortAccuracy':.25}


def native_name(value):
    if isinstance(value, (list, tuple)):
        require(len(value) == 1, 'One native object per physical node required')
        value = value[0]
    name = value if isinstance(value, str) else getattr(value, 'name', None)
    require(isinstance(name, str) and bool(name), 'One named native object required')
    return name


def require(ok, message):
    if not ok:
        raise ValueError('HFSS coax coupling: ' + message)


def selected(simir):
    return isinstance(simir.get('metadata', {}).get('coax_coupling'), dict)


def canonical_input(simir):
    """Use the existing source-bound licensed canonical packaging contract."""
    from copy import deepcopy
    from . import data_protocol
    result = deepcopy(simir)
    result['studies'][0]['solver_hints']['resource_policy'] = resource_policy()
    require(plan(result)['accepted'], 'Closed coupon must pass before canonical binding')
    request = {'coupon': deepcopy(result['metadata']['coax_coupling'])}
    result['metadata']['canonical_design'] = {'kind': 'uniform_coax', 'request': request,
        'request_encoding': data_protocol.ENCODING, 'request_sha256': data_protocol.canonical_sha256(request)}
    return result


def resource_policy():
    """Project the existing exact four-core policy; no new policy or audit."""
    from .backend import load_backend
    h = load_backend()
    return {'policy_id': h.CLOSED_RESOURCE_POLICY_ID,
        'policy_uri': h.CLOSED_RESOURCE_POLICY_SOURCE_URI,
        'policy_sha256': h.CLOSED_RESOURCE_POLICY_SHA256,
        'policy_byte_count': h.CLOSED_RESOURCE_POLICY_BYTE_COUNT,
        'requested_tasks': 1, 'requested_cores': 4, 'requested_gpus': 0,
        'require_vendor_actual_equals_requested': True, 'require_configuration_restoration': True}


def plan(simir):
    """Admit only the three frozen meshes of this explicit physical coupon."""
    if 'retained_lf_continuation' in simir.get('metadata', {}).get('coax_coupling', {}):
        scoped = globals().get('_standalone_lf_continuation')
        if scoped is None:
            from . import coax_lf_continuation as scoped
        return scoped.plan(simir, base_plan=plan)
    if 'retained_lf_checkpoint' in simir.get('metadata', {}).get('coax_coupling', {}):
        scoped = globals().get('_standalone_lf_checkpoint')
        if scoped is None:
            from . import coax_lf_checkpoint as scoped
        return scoped.plan(simir, base_plan=plan)
    if simir.get('metadata', {}).get('coax_coupling', {}).get('lf_expression') is not None:
        scoped = globals().get('_standalone_lf_expression')
        if scoped is None:
            from . import coax_lf_expression as scoped
        return scoped.plan(simir, base_plan=plan)
    retained = simir.get('metadata', {}).get('coax_coupling', {}).get('retained_export', {})
    if isinstance(retained, dict) and retained.get('action') == 'reopen_completed_curved_coax_for_terminal_integral_refinement_only':
        from copy import deepcopy
        try:
            require(set(retained) == {'action', 'source_run_root', 'original_native_run_id',
                'host_reconciliation_receipt', 'rust_helper_executable', 'closed_loss_reference_root'}
                and all(isinstance(v, str) and v.strip() and len(v) <= 4096 and '\0' not in v
                    for v in retained.values()), 'Exact fixed-Q terminal-refinement request required')
            original = deepcopy(simir)
            original['metadata']['coax_coupling'].pop('retained_export')
            result = plan(original)
            require(result['accepted'] and result['profile'] == CURVED_PROFILE
                and original['metadata']['coax_coupling']['mesh_index'] == 0,
                'Only the exact completed first curved pilot supplies this refinement')
            result['retained_terminal_refinement_only'] = True
            result['retained_terminal_refinement_request'] = retained
            result['coupon'] = simir['metadata']['coax_coupling']
            return result
        except (KeyError, TypeError, ValueError) as error:
            return {'schema': 'metaclaw.hfss_native_acceptance_plan/1.0',
                'profile': CURVED_PROFILE, 'accepted': False, 'reasons': [str(error)]}
    if isinstance(retained, dict) and retained.get('action') == 'reopen_completed_curved_coax_for_coherent_loss_only':
        from copy import deepcopy
        try:
            require(set(retained) == {'action', 'source_run_root', 'original_native_run_id',
                'host_reconciliation_receipt', 'rust_helper_executable'} and all(
                isinstance(v, str) and v.strip() and len(v) <= 4096 and '\0' not in v
                for v in retained.values()), 'Exact successful-curved zero-Analyze field-loss request required')
            original = deepcopy(simir)
            original['metadata']['coax_coupling'].pop('retained_export')
            result = plan(original)
            require(result['accepted'] and result['profile'] == CURVED_PROFILE
                and original['metadata']['coax_coupling']['mesh_index'] == 0,
                'Only the exact completed first curved pilot can supply this reference')
            result['retained_field_loss_only'] = True
            result['retained_field_loss_request'] = retained
            result['coupon'] = simir['metadata']['coax_coupling']
            return result
        except (KeyError, TypeError, ValueError) as error:
            return {'schema': 'metaclaw.hfss_native_acceptance_plan/1.0',
                'profile': CURVED_PROFILE, 'accepted': False, 'reasons': [str(error)]}
    if simir.get('metadata', {}).get('coax_coupling', {}).get('numerical_policy', {}).get('kind') == 'annular_three_mode_ports_only_v2':
        from types import SimpleNamespace
        scoped = globals().get('_standalone_ports_only')
        if scoped is None:
            from simulation.adapters.hfss_construction import coax_ports_only as scoped
        return scoped.plan(simir, coax=SimpleNamespace(plan=plan, dual_hints=dual_hints))
    result = {'schema': 'metaclaw.hfss_native_acceptance_plan/1.0',
        'profile': PROFILE, 'accepted': False, 'reasons': []}
    try:
        c = simir['metadata']['coax_coupling']
        require(c['schema'] == SCHEMA and c['physical_qualified'] is False,
                'Exact scoped coupon metadata required')
        is_dual = dual(simir)
        p2 = 'numerical_accuracy' in c
        if p2:
            require(is_dual and c['numerical_accuracy'] == second_order_hints(),
                'Only the explicit second-order numerical variant is admitted')
        if 'numerical_policy' in c:
            require(c['numerical_policy'] == dual_hints(), 'Unknown numerical-policy variant')
        if is_dual:
            result['profile'] = DUAL_P2_PROFILE if p2 else DUAL_PROFILE
        curved='numerical_surface' in c
        if curved:
            require(p2 and 'retained_resume'not in c and 'retained_export'not in c
                and curved_surface_hints(c.get('mesh_index'))==c['numerical_surface'], 'Exact distinct fresh curved-surface family required')
            result['profile']=CURVED_PROFILE
        if 'retained_resume' in c:
            value=c['retained_resume']
            require(p2 and c['mesh_index']==0 and 'retained_export' not in c
                and isinstance(value,dict) and set(value)==set(RESUME_KEYS)
                and value.get('action')==RESUME_ACTION
                and all(isinstance(value.get(k),str) and value[k].strip() for k in RESUME_KEYS),
                'Exact closed unchanged partial checkpoint resume request required')
        require(simir['units']['length'] == 'mm' and c['mesh_index'] in (0, 1, 2),
                'Explicit mm geometry and bounded mesh index required')
        expected = dict(inner_radius_mm=.2, outer_bore_radius_mm=.6980685914923684,
            outer_radius_mm=.6980685914923684+.2, length_mm=1.,
            relative_permittivity=2.25, conductivity_s_m=58e6)
        require(all(type(c.get(k)) in (int, float) and c[k] == v for k, v in expected.items()),
                'Frozen physical geometry/material differs')
        require(c['surface_model'] == 'material_derived_smooth_half_space_impedance'
            and c['source_powers_w'] == {'P1': 1., 'P2': 0.}
            and c['source_phase_deg'] == 0. and c['reference_ohms'] == 50.
            and c['quadrature_counts'] == [32, 64]
            and c['observation_frequencies_hz'] == [1e8]+[2e9*k for k in range(1, 8)],
            'Explicit surface/source/observation contract differs')
        a, b, outer, length = (c[k] for k in ('inner_radius_mm',
            'outer_bore_radius_mm', 'outer_radius_mm', 'length_mm'))
        geometries = {
            'outer_conductor': ('cylinder', outer, length, [0., 0., length/2]),
            'outer_bore_tool': ('cylinder', b, length, [0., 0., length/2]),
            'dielectric': ('cylinder', b, length, [0., 0., length/2]),
            'inner_bore_tool': ('cylinder', a, length, [0., 0., length/2]),
            'inner_conductor': ('cylinder', a, length, [0., 0., length/2]),
            'port_in': ('plane', 2*b, 2*b, [0., 0., 0.]),
            'port_out': ('plane', 2*b, 2*b, [0., 0., length]),
        }
        nodes = {n['id']: n for n in simir['nodes']}
        frames = {f['id']: f for f in simir['frames']}
        require(set(nodes) == set(geometries), 'Exact node roster required')
        for name, (kind, r, h, position) in geometries.items():
            node = nodes[name]; g = node['geometry']; p = g['parameters']
            frame = frames[node['frame']]
            require(g['kind'] == kind and frame['parent'] == 'world'
                and frame['transform']['translation'] == position
                and frame['transform']['rotation'] == {'kind': 'euler_xyz', 'value': [0., 0., 0.]}
                and frame['transform']['scale'] == [1., 1., 1.],
                'Frozen centered geometry frame differs: '+name)
            require((p == {'radius': r, 'height': h, 'axis': 'z'}) if kind == 'cylinder'
                else p == {'orientation': 'XY', 'size': [r, h],
                    'aperture': {'kind': 'annulus', 'inner_radius': a, 'outer_radius': b}},
                'Explicit annular aperture or solid primitive differs: '+name)
        require(simir['relations'] == [
            {'id': 'make_outer_bore', 'kind': 'boolean_subtract', 'source': 'outer_bore_tool',
             'target': 'outer_conductor', 'properties': {'keep_originals': False}},
            {'id': 'make_dielectric_annulus', 'kind': 'boolean_subtract', 'source': 'inner_bore_tool',
             'target': 'dielectric', 'properties': {'keep_originals': False}}],
            'Ordered subtract roster differs')
        materials = {m['id']: m for m in simir['materials']}
        require(len(materials) == 2, 'Exactly two explicit material laws required')
        for name, node in nodes.items():
            slots = node['material_slots']
            if name.startswith('port_'):
                require(slots == [], 'Ports must be unassigned sheets')
                continue
            require(len(slots) == 1, 'Single body material required')
            material = materials[slots[0]['material_id']]
            em = material['domains']['em']
            copper = name in ('inner_conductor', 'outer_conductor')
            for key, value in dict(relative_permittivity=1. if copper else 2.25,
                relative_permeability=1., conductivity=58e6 if copper else 0., loss_tangent=0.).items():
                require(em[key]['kind'] == 'constant' and em[key]['value'] == value,
                        'Explicit material law differs: '+name+'/'+key)
        ports = simir['excitations']
        require(len(ports) == 2 and not simir.get('boundaries'), 'Two ports and no extra boundaries required')
        for port, name, z, power in zip(ports, ('P1', 'P2'), (0., length), (1., 0.)):
            w = port['waveform']
            require(port['id'] == name and port['kind'] == 'wave_port'
                and port['target_node'] == ('port_in' if name == 'P1' else 'port_out')
                and port['power'] == {'value': power, 'unit': 'W'}
                and port['modal_contract'] == {'mode_labels': ['TEM'], 'phase': {'value': 0., 'unit': 'deg'},
                    'source_state': 'active' if power else 'passive'}
                and w == {'integration_line': {'start': [a, 0., z], 'end': [b, 0., z]},
                    'modes': 1, 'impedance': {'value': 50., 'unit': 'ohm'}, 'renormalize': True,
                    'deembed': {'value': 0., 'unit': 'mm'}, 'characteristic_impedance': 'Zpi',
                    'signal_node': 'inner_conductor', 'reference_node': 'outer_conductor',
                    'create_pec_cap': False}, 'Frozen TEM port/source differs')
        require(len(simir['studies']) == 1, 'One study required')
        study = simir['studies'][0]
        resource = study['solver_hints']['resource_policy']
        require(set(resource) == {'policy_id', 'policy_uri', 'policy_sha256', 'policy_byte_count',
            'requested_tasks', 'requested_cores', 'requested_gpus',
            'require_vendor_actual_equals_requested', 'require_configuration_restoration'}
            and resource['policy_id'] == 'hfss-acquisition-resource-ramp-v1'
            and resource['policy_uri'] == 'python/simulation/adapters/assets/resource-policy-v1.yaml'
            and isinstance(resource['policy_sha256'], str) and len(resource['policy_sha256']) == 64
            and type(resource['policy_byte_count']) is int and resource['policy_byte_count'] > 0
            and resource['requested_tasks'] == 1 and resource['requested_cores'] == 4
            and resource['requested_gpus'] == 0
            and resource['require_vendor_actual_equals_requested'] is True
            and resource['require_configuration_restoration'] is True,
            'Existing exact four-core resource policy binding is required')
        require(study['frequency'] == {'value': 14.01, 'unit': 'GHz'}
            and study['solver_hints']['hfss_solution_type'] == 'modal'
            and study['solver_hints']['evidence_policy'] == {'basis_order': 2 if p2 else 1,
                'current_adapter_applies_setup_policy': True, 'max_delta_s': 1e-5 if p2 else .005,
                'maximum_passes': 12, 'minimum_passes': 2, 'minimum_converged_passes': 2,
                'percent_refinement': 20}, 'Frozen adaptive policy differs')
        if is_dual:
            require(study['solver_hints'].get('coax_dual_sweep_policy') == dual_hints(),
                    'Explicit closed dual-sweep lowering policy required')
        expected_refinements = [{'id': 'mesh_'+name, 'target': name,
            'inside_selection': False,
            'max_cell_size': {'value': (.10 if name=='inner_conductor' else .30) if curved else
                (([.10, .075, .05] if name == 'inner_conductor' else [.30, .225, .15])
                if is_dual else [.05, .03333333333333333, .022222222222222223])[c['mesh_index']],
                             'unit': 'mm'}} for name in
            ['outer_conductor', 'dielectric', 'inner_conductor', 'port_in', 'port_out']]
        require(study['mesh']['local_refinements'] == expected_refinements,
                'Frozen surface-only refinement roster differs')
        frequencies = sorted(set([1e8, 14.01e9]
            + [2e9*k+offset for k in range(1, 8) for offset in (-7e6, -3e6, -1e6, 0., 1e6, 3e6, 7e6)]))
        if is_dual:
            require(study['sweeps'] == [
                {'name': 'ObservationFields', 'sweep_type': 'Discrete', 'frequencies':
                    [{'value': f, 'unit': 'Hz'} for f in c['observation_frequencies_hz']], 'save_fields': True},
                {'name': 'AllHarmonics', 'sweep_type': 'Interpolating',
                    'frequencies': [{'value': f, 'unit': 'Hz'} for f in frequencies], 'save_fields': False}],
                'Exact direct-field/interpolating-network roster and order required')
            require(study['outputs'] == [
                {'kind': 's_parameters', 'target': 'full_network', 'format': 'touchstone', 'properties': {'sweep': sweep}}
                for sweep in ['AllHarmonics', 'ObservationFields']], 'Both explicit native network export roles required')
        else:
            require(study['sweeps'] == [{'name': 'AllHarmonics', 'sweep_type': 'Discrete',
                'frequencies': [{'value': f, 'unit': 'Hz'} for f in frequencies], 'save_fields': True}],
                'Complete frozen discrete RF roster required')
        result.update(accepted=True, coupon=c, surviving_nodes=['outer_conductor', 'dielectric',
            'inner_conductor', 'port_in', 'port_out'], expected_materials={name:
            nodes[name]['material_slots'][0]['material_id'] for name in
            ('outer_conductor', 'inner_conductor', 'dielectric')}, frequencies_hz=frequencies,
            canonical_admission_verified=False)
    except (KeyError, TypeError, ValueError) as exc:
        result['reasons'].append({'code': 'closed_coax_coupon_contract', 'message': str(exc)})
    return result


def interpolation_study(study):
    return study.get('solver_hints', {}).get('coax_dual_sweep_policy') == dual_hints()


def normalized_dual_sweeps(study):
    require(interpolation_study(study) and study['id'] == 'coax_full_network',
        'Exact closed dual-sweep study required')
    frequencies = sorted(set([1e8, 14.01e9] + [2e9*k+d for k in range(1, 8)
        for d in (-7e6, -3e6, -1e6, 0., 1e6, 3e6, 7e6)]))
    rosters = [[1e8]+[2e9*k for k in range(1, 8)], frequencies]
    expected = [{'name': name, 'sweep_type': kind,
        'frequencies': [{'value': f, 'unit': 'Hz'} for f in roster], 'save_fields': fields}
        for name, kind, roster, fields in zip(['ObservationFields', 'AllHarmonics'],
            ['Discrete', 'Interpolating'], rosters, [True, False])]
    require(study['sweeps'] == expected, 'Exact ordered source frequency rosters required')
    return [{'study_id': study['id'], 'name': item['name'], 'valid': True,
        'sweep_type': item['sweep_type'], 'frequencies_hz': roster, 'points': len(roster),
        'unit': 'Hz', 'save_fields': item['save_fields'], 'save_rad_fields': False}
        for item, roster in zip(expected, rosters)]


def create_interpolating_sweep(hfss, setup, study, spec):
    """Lower exact51outputs over one continuous domain, never51directsolves."""
    require(interpolation_study(study) and spec['name'] == 'AllHarmonics'
        and spec['sweep_type'] == 'Interpolating' and spec['save_fields'] is False,
        'Only exact closed network-interpolation lowering admitted')
    frequencies = spec['frequencies_hz']
    require(len(frequencies) == 51 and frequencies[0] == 1e8 and frequencies[-1] == 14.01e9,
        'Exact frozen interpolation output domain required')
    # Actual v242 rejects SinglePoints in Interpolating sweeps. Adjacent
    # LinearStep segments each contain their two endpoints; their unique union
    # is exactly the declared output roster, with no extra requested sample.
    sweep = hfss.create_linear_step_sweep(setup=setup.name, unit='Hz', start_frequency=frequencies[0],
        stop_frequency=frequencies[1], step_size=frequencies[1]-frequencies[0],
        name=spec['name'], save_fields=False, save_rad_fields=False, sweep_type='Interpolating')
    require(sweep and sweep.name == spec['name'], 'Native network interpolation sweep not created')
    sweep.props['InterpTolerance'] = .1
    sweep.props['InterpMaxSolns'] = 16
    require(sweep.update() is True, 'Native exact interpolation controls not applied')
    for first, last in zip(frequencies[1:-1], frequencies[2:]):
        require(sweep.add_subrange('LinearStep', first, last, last-first, unit='Hz') is True,
            'Native exact interpolated output subrange failed')
    return {'study_id': study['id'], 'setup': setup.name, 'name': spec['name'], 'sweep_type': 'Interpolating',
        'frequencies_hz': frequencies, 'points': len(frequencies), 'save_fields': False, 'save_rad_fields': False,
        'closed_interpolation_policy': DUAL_POLICY,
        'native_range_encoding': 'adjacent_linear_step_endpoint_union',
        'interpolation_tolerance_percent': .1, 'maximum_basis_solutions': 16,
        'output_points_are_direct_fullfield_solves': False}


def verify_saved_interpolating_sweep(source, saved):
    """Check actual serialized native interpolation controls and all ranges."""
    from .quantities import quantities_equal, integer_equal
    require(source.get('closed_interpolation_policy') == DUAL_POLICY
        and source.get('name') == 'AllHarmonics' and source.get('points') == 51
        and source.get('interpolation_tolerance_percent') == .1
        and source.get('maximum_basis_solutions') == 16, 'Exact saved interpolation policy required')
    props = saved['properties']; frequencies = source['frequencies_hz']
    require(source.get('native_range_encoding') == 'adjacent_linear_step_endpoint_union'
        and props.get('RangeType') == 'LinearStep'
        and props.get('Type') == 'Interpolating' and props.get('SaveFields') == 'false'
        and props.get('SaveRadFields') == 'false' and props.get('IsEnabled') == 'true'
        and quantities_equal(.1, props.get('InterpTolerance'), dimension='dimensionless')
        and integer_equal(16, props.get('InterpMaxSolns')), 'Saved native interpolation controls differ')
    require(all(quantities_equal(str(value)+'Hz', props.get(key), dimension='frequency', allow_unit_conversion=True)
        for key, value in [('RangeStart', frequencies[0]), ('RangeEnd', frequencies[1]),
                          ('RangeStep', frequencies[1]-frequencies[0])]),
        'Saved native interpolation first endpoint segment differs')
    containers = saved['children']
    require(len(containers) == 1 and containers[0]['name'] == 'SweepRanges'
        and len(containers[0]['children']) == 49, 'Saved native interpolation output ranges differ')
    for first, last, node in zip(frequencies[1:-1], frequencies[2:], containers[0]['children']):
        values = node['properties']
        require(node['name'] == 'Subrange' and not node['children']
            and values.get('RangeType') == 'LinearStep'
            and all(quantities_equal(str(value)+'Hz', values.get(key), dimension='frequency', allow_unit_conversion=True)
                for key, value in [('RangeStart',first),('RangeEnd',last),('RangeStep',last-first)]),
            'Saved native interpolation endpoint union differs or unsupported SinglePoints present')
    return {'name': saved['name'], 'source': source, 'saved_props': props,
        'saved_subranges': containers[0]['children'], 'verified': True, 'native_reopen_verified': False}


def verify_reopened_sweeps(hfss, simir, project_path, records):
    """Uncached native roster plus serialized controls, after actual reopening."""
    from .setups import verify_saved_setups
    study = simir['studies'][0]; analysis = hfss.odesign.GetModule('AnalysisSetup')
    require(list(analysis.GetSetups()) == [study['id']]
        and list(analysis.GetSweeps(study['id'])) == [v['name'] for v in study['sweeps']],
        'Actual reopened native setup/sweep roster differs')
    from . import coax_lf_expression
    result = (coax_lf_expression.verify_saved_setup_records(simir,project_path,records)
        if coax_lf_expression.selected(simir) else verify_saved_setups(project_path, records))
    result['native_reopen_verified'] = True
    result['uncached_analysis_setup_roster_verified'] = True
    return result


def field_solution(simir, setup_name):
    return setup_name + (' : ObservationFields' if dual(simir) else ' : AllHarmonics')


def network_export_roles(simir, study, exported):
    """Bind actual native files to their source-declared output indexes."""
    p = plan(simir); require(p['accepted'], str(p['reasons']))
    files = [Path(v) for v in exported if Path(v).suffix.casefold() == '.s2p']
    expected = 2 if dual(simir) else 1
    require(len(files) == expected, 'Complete exact network export roster required')
    result = {}
    for index, role in enumerate(['network', 'direct_field_network'][:expected]):
        name = study['id'] + '_full_network_' + str(index) + '.s2p'
        matches = [v for v in files if v.name == name]
        require(len(matches) == 1 and matches[0].is_file(), 'Declared source output role missing: ' + role)
        result[role] = str(matches[0])
    return {'schema': 'metaclaw.coax-network-export-roles/1', 'accepted': True, 'roles': result,
        'network_method': 'Interpolating' if dual(simir) else 'Discrete',
        'direct_saved_field_frequencies_hz': p['coupon']['observation_frequencies_hz'] if dual(simir) else p['frequencies_hz']}


def create_annular_sheet(hfss, simir, node):
    """Create the source-declared annulus, in its local XY frame, exactly."""
    p = plan(simir); require(p['accepted'], str(p['reasons']))
    require(node['id'] in ('port_in', 'port_out'), 'Only closed annular port nodes admitted')
    aperture = node['geometry']['parameters']['aperture']
    name = node['label']; bore = name + '_annular_bore_tool'
    require(name not in hfss.modeler.object_names and bore not in hfss.modeler.object_names,
            'Annular sheet or temporary tool identity already exists')
    sheet = hfss.modeler.create_circle(orientation='XY', origin=['0mm', '0mm', '0mm'],
        radius=str(aperture['outer_radius'])+'mm', name=name, is_covered=True)
    tool = hfss.modeler.create_circle(orientation='XY', origin=['0mm', '0mm', '0mm'],
        radius=str(aperture['inner_radius'])+'mm', name=bore, is_covered=True)
    require(sheet and tool and hfss.modeler.subtract(name, bore, keep_originals=False) is True,
            'Native annulus subtraction failed')
    require(bore not in hfss.modeler.object_names and name in hfss.modeler.object_names,
            'Native annulus did not consume exactly its temporary bore tool')
    return hfss.modeler[name]


def aperture_geometry(hfss, simir, objects, *, quantities, port_records=None, observing_existing_ports=False):
    """Read uncached native area, plane, circular edges and boundary identity.

    The normal axis follows from the measured planar face and sampled circular
    edges. Its outward sign is fixed by the actual dielectric interval, not by
    PyAEDT's circle-normal property (which does not support circular faces).
    """
    p = plan(simir); require(p['accepted'], str(p['reasons']))
    require(type(observing_existing_ports) is bool, 'Explicit existing-port observation mode required')
    if observing_existing_ports:
        completed_export = p['coupon'].get('retained_export',{}).get('action')=='reopen_completed_resumed_dual_sweep_only'
        completed_field_loss = p['profile']==CURVED_PROFILE and (
            p.get('retained_field_loss_only') is True or p.get('retained_terminal_refinement_only') is True)
        observed_lf3 = p.get('retained_lf_checkpoint_only') is True and p.get('native_Analyze_allowed') is False
        require(((p['profile']==DUAL_P2_PROFILE and ('retained_resume' in p['coupon'] or completed_export))
            or completed_field_loss or observed_lf3) and port_records is not None,
            'Unverified records may only enter an exact closed source-bound observation path')
    c = p['coupon']; a, b, length = (c[k] for k in
        ('inner_radius_mm', 'outer_bore_radius_mm', 'length_mm'))
    rows = []
    for node, z, normal in [('port_in', 0., [0., 0., -1.]), ('port_out', length, [0., 0., 1.])]:
        name = native_name(objects[node]); obj = hfss.modeler[name]
        faces = list(hfss.oeditor.GetFaceIDs(name))
        require(str(obj.object_type).casefold() == 'sheet' and len(faces) == 1,
                'Native annular aperture must be exactly one sheet face')
        face = int(faces[0]); raw_area = hfss.oeditor.GetFaceArea(face)
        parsed = quantities.parse_quantity(raw_area, dimension='dimensionless')
        expected_area = math.pi*(b*b-a*a)
        require(parsed is not None and quantities.numeric_equal(expected_area, parsed[0], abs_tol=expected_area*1e-6),
                'Actual native mm^2 port aperture is not the declared annulus')
        center = list(hfss.oeditor.GetFaceCenter(face))
        require(len(center) == 3 and all(quantities.quantities_equal(str(v)+'mm', str(e)+'mm',
            dimension='length', abs_tol=1e-7) for v, e in zip(center, [0., 0., z])),
            'Native annular planar-face center differs')
        bounds = list(obj.bounding_box)
        require(len(bounds) == 6 and all(quantities.quantities_equal(str(v)+'mm', str(e)+'mm',
            dimension='length', abs_tol=1e-7) for v, e in zip(bounds, [-b, -b, z, b, b, z])),
            'Native annulus bounds or z plane differ')
        edges = list(hfss.oeditor.GetEdgeIDsFromFace(face))
        require(len(edges) == 2, 'Native annulus must have exactly inner and outer circular edges')
        circles = []
        for edge in edges:
            samples = [list(hfss.oeditor.GetEdgePositionAtNormalizedParameter(int(edge), t)) for t in (0., .25, .5, .75)]
            require(all(len(point) == 3 and all(quantities.parse_quantity(str(v), dimension='dimensionless') is not None
                for v in point) for point in samples), 'Native circular-edge samples are nonfinite')
            radius = math.hypot(float(samples[0][0]), float(samples[0][1]))
            require(all(abs(math.hypot(float(point[0]), float(point[1]))-radius) <= 1e-7
                and abs(float(point[2])-z) <= 1e-7 for point in samples),
                'Native aperture edge is not circular in its declared z plane')
            circles.append({'edge_id': int(edge), 'radius_mm': radius, 'samples_mm': samples})
        require(all(abs(v-e) <= 1e-7 for v, e in zip(sorted(r['radius_mm'] for r in circles), [a, b])),
                'Native inner/outer aperture radii differ')
        if port_records is not None:
            record = next((r for r in port_records if r['excitation_id'] == ('P1' if node == 'port_in' else 'P2')), None)
            require(record is not None and (record.get('readback_verified') is True or
                observing_existing_ports and record.get('readback_verified') is False), 'Verified port record missing')
            boundary = [v for v in hfss.boundaries if v.name == record['boundary_name']]
            require(len(boundary) == 1, 'Native annular wave boundary missing or duplicated')
            props = dict(boundary[0].props)
            raw_objects = props.get('Objects', [])
            raw_faces = props.get('Faces', [])
            assigned_objects = [] if raw_objects is None else list(raw_objects) if isinstance(raw_objects, (list, tuple)) else [raw_objects]
            assigned_faces = [] if raw_faces is None else list(raw_faces) if isinstance(raw_faces, (list, tuple)) else [raw_faces]
            object_id = getattr(obj, 'id', None)
            require(type(object_id) is int and object_id > 0, 'Actual annular object identity missing')
            # AEDT saved boundaries retain object IDs; a newly constructed
            # PyAEDT wrapper can expose their names instead. Both must resolve
            # to this exact measured native object, never another sheet/body.
            object_match = len(assigned_objects) == 1 and str(assigned_objects[0]) in (name, str(object_id))
            face_match = len(assigned_faces) == 1 and str(assigned_faces[0]) == str(face)
            require((object_match and not assigned_faces) or (not assigned_objects and face_match),
                'Actual wave boundary does not bind exactly the measured annular aperture: '
                + repr({'raw_objects': raw_objects, 'raw_faces': raw_faces, 'expected_object': name,
                    'expected_object_id': object_id, 'expected_face_id': face}))
            direct_assignment = list(hfss.oboundary.GetBoundaryAssignment(record['boundary_name']))
            require(len(direct_assignment) == 1 and str(direct_assignment[0]) in (str(object_id), str(face)),
                'Uncached native boundary assignment does not resolve to the measured annular object/face')
            oo = dict(boundary[0].properties)
            modes_count = quantities.parse_quantity(oo.get('Num Modes'), dimension='dimensionless')
            from .coax_ports_only import selected as ports_only_selected
            ports_only = ports_only_selected(simir)
            expected_modes = 3 if ports_only else 1
            require(oo.get('Name') == record['boundary_name'] and oo.get('Type') == 'Wave Port'
                and modes_count is not None and modes_count[0] == expected_modes and oo.get('Deembed') is False
                and oo.get('Renorm All Modes') is True and quantities.quantities_equal('50ohm', oo.get('Renorm Imped'),
                    dimension='impedance', default_unit='ohm'), 'Actual native wave-port mode/renormalization differs')
            modes = dict(props.get('Modes', {}))
            require(len(modes) == expected_modes, 'Exact saved native mode roster required')
            by_number = {str(mode.get('ModeNum')): dict(mode) for mode in modes.values()}
            require(set(by_number) == {str(i) for i in range(1,expected_modes+1)}, 'Unique actual native mode numbers required')
            if ports_only:
                require(all(by_number[str(i)].get('UseIntLine') is False for i in (2,3)),
                    'Extra natural port modes must have no artificial voltage line')
            mode = by_number['1']
            require(str(mode.get('ModeNum')) == '1' and mode.get('UseIntLine') is True
                and mode.get('CharImp') == 'Zpi' and quantities.quantities_equal('50ohm', mode.get('RenormImp'),
                    dimension='impedance', default_unit='ohm'), 'Saved native TEM mode definition differs')
            line = dict(mode.get('IntLine', {}))
            if 'Start' in line and 'End' in line:
                endpoints = [list(line['Start']), list(line['End'])]
            else:
                positions = line.get('GeometryPosition', [])
                require(isinstance(positions, list) and len(positions) == 2,
                    'Saved native integration line endpoint roster differs')
                endpoints = []
                for position in positions:
                    require(position.get('hasXYZ') is True and position.get('IsAttachedToEntity') is True
                        and str(position.get('EntityID')) in [str(e) for e in edges],
                        'Saved integration line is not attached to an actual annular edge')
                    endpoints.append([position[k] for k in ('XPosition', 'YPosition', 'ZPosition')])
            require(all(len(point) == 3 and all(quantities.quantities_equal(str(expected)+'mm', observed,
                dimension='length', default_unit='mm', allow_unit_conversion=True, abs_tol=1e-7)
                for observed, expected in zip(point, expected_point)) for point, expected_point in
                    zip(endpoints, ([a, 0., z], [b, 0., z]))), 'Native integration line physical endpoints/polarity differ')
        rows.append({'node_id': node, 'object_name': name, 'face_id': face, 'raw_area_mm2': raw_area,
            'expected_area_mm2': expected_area, 'center_mm': center, 'bounds_mm': bounds,
            'edge_circles': circles, 'normal_axis_from_native_planar_geometry': [0., 0., 1.],
            'dielectric_outward_normal': normal, 'boundary_binding_checked': port_records is not None})
        if port_records is not None:
            rows[-1]['native_boundary_assignment'] = {'raw_objects': raw_objects, 'raw_faces': raw_faces,
                'measured_object_id': object_id, 'measured_face_id': face,
                'uncached_native_assignment': direct_assignment, 'native_oo_properties': oo,
                'integration_line_endpoints_mm_storage': endpoints}
    return {'schema': 'metaclaw.hfss-coax-annular-apertures/1', 'accepted': True, 'ports': rows,
        'existing_ports_observed_without_prior_construction_receipt': observing_existing_ports}


def material_and_geometry(hfss, simir, objects, *, quantities, apply_surface=True):
    """Apply surface treatment and read actual native attributes/volumes/bounds."""
    p = plan(simir); require(p['accepted'], str(p['reasons']))
    c = p['coupon']; a, b, r, length = (c[k] for k in
        ('inner_radius_mm', 'outer_bore_radius_mm', 'outer_radius_mm', 'length_mm'))
    expected = {'inner_conductor': (a, math.pi*a*a*length),
        'outer_conductor': (r, math.pi*(r*r-b*b)*length),
        'dielectric': (b, math.pi*(b*b-a*a)*length)}
    rows = []
    for node, (radius, volume) in expected.items():
        name = native_name(objects[node])
        require(isinstance(name, str) and name, 'One actual solid per node required')
        obj = hfss.modeler[name]
        inside = node == 'dielectric'
        if apply_surface:
            obj.solve_inside = inside
        raw_inside = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', name, 'Solve Inside')
        require(str(raw_inside).casefold() in ('true', '1') if inside else
                str(raw_inside).casefold() in ('false', '0'), 'Native SolveInside differs')
        raw_material = hfss.oeditor.GetPropertyValue('Geometry3DAttributeTab', name, 'Material')
        require(str(raw_material).strip('"') == p['expected_materials'][node], 'Native material identity differs')
        native_volume = hfss.oeditor.GetObjectVolume(name)
        parsed_volume = quantities.parse_quantity(native_volume, dimension='dimensionless')
        require(parsed_volume is not None and quantities.numeric_equal(volume, parsed_volume[0],
            abs_tol=volume*1e-6), 'Native analytic mm^3 volume differs')
        bounds = list(obj.bounding_box)
        expected_bounds = [-radius, -radius, 0., radius, radius, length]
        require(len(bounds) == 6 and all(quantities.quantities_equal(str(v)+'mm', str(o)+'mm',
            dimension='length', abs_tol=1e-7) for v, o in zip(expected_bounds, bounds)),
            'Native post-boolean bounds differ')
        rows.append(dict(node_id=node, object_name=name, raw_material=raw_material,
            raw_solve_inside=raw_inside, raw_volume_mm3=native_volume, bounding_box_mm=bounds))
    return {'schema': 'metaclaw.hfss-coax-material-geometry/1', 'accepted': True,
        'objects': rows, 'apertures': aperture_geometry(hfss, simir, objects, quantities=quantities),
        'surface_approximation_qualified': False}


def source_state(hfss, port_records, *, quantities, apply=True):
    require(len(port_records) == 2 and all(p.get('readback_verified') is True for p in port_records),
            'Two verified native port definitions required')
    names = {p['excitation_id']: p['boundary_name'] for p in port_records}
    require(set(names) == {'P1', 'P2'}, 'Native source IDs differ')
    if apply:
        require(hfss.edit_sources({names['P1']+':1': ('1W', '0deg'), names['P2']+':1': ('0W', '0deg')},
            include_port_post_processing=True, max_available_power=None, use_incident_voltage=False) is True,
            'Native EditSources did not return True')
    module = hfss.osolution
    raw = {key: list(getattr(module, method)()) for key, method in dict(names='GetAllSources',
        modes='GetAllSourceModes', magnitudes='GetAllSourceMagnitudes', phases='GetAllSourcePhases').items()}
    require(set(raw['names']) == set(names.values()) and len(raw['names']) == 2
        and len(raw['modes']) == 2 and all(quantities.integer_equal(1, v) for v in raw['modes'])
        and len(raw['magnitudes']) == len(raw['phases']) == 2,
        'Native source roster/modes differ')
    for port, power in [('P1', 1.), ('P2', 0.)]:
        index = raw['names'].index(names[port])
        require(quantities.quantities_equal(str(power)+'W', raw['magnitudes'][index], dimension='power',
            allow_unit_conversion=True) and quantities.quantities_equal('0deg', raw['phases'][index],
            dimension='angle', allow_unit_conversion=True), 'Native source magnitude/phase differs')
    post = module.GetIncludePortPostProcessing()
    require(type(post) in (bool, int) and post in (True, 1), 'Native port postprocessing differs')
    return {'schema': 'metaclaw.hfss-coax-sources/1', 'accepted': True, 'raw': raw,
        'include_port_post_processing_raw': post, 'incident_powers_w': {'P1': 1., 'P2': 0.}}


def export_observations(hfss, simir, objects, solution, output_dir, *, quantities):
    """Export exact declared SI point values and copper-loss calculator files.

    Integration and scientific comparison occur in Rust; no Python field
    integration, power reconstruction or synthetic replacement is performed.
    """
    p = plan(simir); require(p['accepted'], str(p['reasons']))
    c = p['coupon']; root = Path(output_dir); root.mkdir(exist_ok=False)
    calc = hfss.odesign.GetModule('FieldsReporter')
    a, b, length = (c[k]*1e-3 for k in ('inner_radius_mm', 'outer_bore_radius_mm', 'length_mm'))
    points = []; groups = []
    for n in c['quadrature_counts']:
        for z in (.25*length, .5*length, .75*length):
            start = len(points)
            for j in range(n):
                angle = 2*math.pi*(j+.5)/n; radius = (a+b)/2
                points.append([radius*math.cos(angle), radius*math.sin(angle), z])
            groups.append({'kind': 'ampere_circle', 'count': n, 'start': start, 'z_m': z,
                'radius_m': (a+b)/2, 'orientation': 'ccw_from_positive_z'})
            start = len(points)
            points.extend([[a+(b-a)*(j+.5)/n, 0., z] for j in range(n)])
            groups.append({'kind': 'voltage_radial_line', 'count': n, 'start': start, 'z_m': z,
                'start_m': a, 'stop_m': b, 'orientation': 'inner_to_outer'})
    point_file = root/'points.pts'
    point_file.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v, '.17g') for v in row)
        for row in points)+'\n', encoding='ascii')
    observations = []
    for frequency in c['observation_frequencies_hz']:
        intrinsics = ['Freq:=', format(frequency, '.17g')+'Hz', 'Phase:=', '0deg']
        channels = []
        for vector in ('E', 'H'):
            for axis, op in zip('xyz', ('ScalarX', 'ScalarY', 'ScalarZ')):
                for part in ('Real', 'Imag'):
                    path = root/(str(int(frequency))+'-'+vector+axis+'-'+part+'.fld')
                    calc.CalcStack('clear'); calc.EnterQty(vector); calc.CalcOp(op); calc.CalcOp(part)
                    calc.ExportToFile(str(path), str(point_file), solution, intrinsics,
                        ['NAME:ExportOption', 'IncludePtInOutput:=', True, 'RefCSName:=', 'Global',
                         'PtInSI:=', True, 'FieldInRefCS:=', True])
                    calc.CalcStack('clear')
                    require(path.is_file() and 0 < path.stat().st_size <= 8*1024*1024,
                        'Native point field export missing/oversized')
                    channels.append({'vector': vector, 'axis': axis, 'part': part,
                        'physical_unit': 'V/m' if vector == 'E' else 'A/m', 'path': str(path)})
        losses = []
        for node in ('inner_conductor', 'outer_conductor'):
            path = root/(str(int(frequency))+'-'+node+'-loss.txt')
            calc.CalcStack('clear'); calc.EnterQty('SurfaceLossDensity')
            calc.EnterSurf(native_name(objects[node])); calc.CalcOp('Integrate')
            calc.CalculatorWrite(str(path), ['Solution:=', solution], intrinsics); calc.CalcStack('clear')
            require(path.is_file() and 0 < path.stat().st_size <= 1024*1024,
                'Native copper loss integral missing/oversized')
            text = path.read_text(encoding='utf-8-sig').splitlines()
            nonempty = [v.strip() for v in text if v.strip()]
            value = quantities.parse_quantity(nonempty[-1], default_unit='W', dimension='power')
            require(value is not None and value[0] >= 0., 'Native copper loss is not finite nonnegative SI power')
            losses.append({'node': node, 'path': str(path), 'raw_scalar': nonempty[-1],
                'unit_context': 'SurfaceLossDensity integrated over native conductor surface, SI watts'})
        observations.append({'frequency_hz': frequency, 'solution': solution,
            'channels': channels, 'copper_loss_integrals': losses})
    return {'schema': 'metaclaw.hfss-coax-observations/1', 'accepted': True,
        'points_m': points, 'quadrature_groups': groups, 'point_file': str(point_file),
        'observations': observations, 'scientific_qualified': False,
        'native_files': [str(point_file)]+[v['path'] for row in observations
            for v in row['channels']+row['copper_loss_integrals']]}
