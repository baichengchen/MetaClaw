"""Explicit same-scene fresh solves inside one admitted owned HFSS session.

The selected reset either removes all solution data or retains only admitted
prepared state while clearing native fields. Native mesh/field readbacks and
current-call matrix-solve/field-recovery timestamps prevent saved-answer replay.
Every export remains a separate, scientifically unqualified result.
"""
from __future__ import annotations

from pathlib import Path
import time

from . import antenna_isolation, antenna_power, antenna_ports, antenna_rf


def require(ok, message):
    if not ok:
        raise ValueError('HFSS resident fresh solve: ' + message)


def capture_project_definition(hfss, project_path, destination):
    """Freeze native definition bytes, without claiming a copied solved-field tree."""
    import shutil
    from .canonical_design import file_record
    require(hfss.save_project() is True, 'Evaluation project definition save failed')
    source, target = Path(project_path), Path(destination)
    require(source.is_file() and not target.exists(), 'Project definition capture must be create-only')
    with source.open('rb') as reader, target.open('xb') as writer:
        shutil.copyfileobj(reader, writer)
    return {'artifact': file_record(target), 'scope': 'native project geometry/material/port/setup definition',
        'native_field_tree_copied': False,
        'solved_field_evidence': 'separate immutable original RF, power-integral and aperture exports for this evaluation',
        'live_project_path': str(source), 'live_project_may_be_reused': True}


def clear_solutions(hfss, setup_name):
    """Use the v242 DeleteFullVariation API; verify actual solution absence."""
    solutions = [setup_name + ' : LastAdaptive', setup_name + ' : DesignSweep']
    before = {name: list(hfss.osolution.ListVariations(name)) for name in solutions}
    require(all(before.values()), 'No completed native solution exists before reset')
    began = time.monotonic_ns()
    returned = hfss.odesign.DeleteFullVariation(['All'], False)
    require(returned is None or returned is True, 'Unexpected DeleteFullVariation return')
    after = {name: list(hfss.osolution.ListVariations(name)) for name in solutions}
    require(all(rows == [] for rows in after.values()), 'Native solutions remain after full reset')
    return {'method': 'odesign.DeleteFullVariation([All], False)', 'before_variations': before,
        'after_variations': after, 'native_return': returned, 'verified': True,
        'reset_seconds': (time.monotonic_ns()-began)/1e9,
        'reuse': {'mesh': False, 'factorization': False, 'basis': False, 'saved_answer': False}}


def _native_flag(value, label):
    require(type(value) in (int, bool) and value in (0, 1), label + ' is not an explicit native 0/1 flag')
    return bool(value)


def solution_state(hfss, setup_name):
    module = hfss.osolution
    variation = str(hfss.odesign.GetNominalVariation())
    solutions = [setup_name + ' : LastAdaptive', setup_name + ' : DesignSweep']
    return {'variation': variation,
        'mesh': _native_flag(module.HasMesh(setup_name, variation), 'HasMesh'),
        'fields': {name: _native_flag(module.HasFields(name, variation), 'HasFields') for name in solutions},
        'matrix_data': {name: _native_flag(module.HasMatrixData(name, variation), 'HasMatrixData') for name in solutions}}


def clear_fields_retain_mesh(hfss, setup_name):
    """Native flags explicitly retain mesh and delete fields/radiated fields.

    Matrix data can remain. Its API flag does not prove a retained LU factor;
    the scenario permits factorization reuse but requires new matrix-work
    evidence and regenerated fields after Analyze.
    """
    began = time.monotonic_ns(); before = solution_state(hfss, setup_name)
    require(before['mesh'] and all(before['fields'].values()), 'Prepared native mesh and fields are required')
    returned = hfss.odesign.DeleteFieldVariation(['All'], False, False, False)
    require(returned is None or returned is True, 'Unexpected DeleteFieldVariation return')
    after = solution_state(hfss, setup_name)
    require(after['variation'] == before['variation'] and after['mesh']
            and not any(after['fields'].values()), 'Native fields were not cleared or the prepared mesh was lost')
    return {'method': 'odesign.DeleteFieldVariation([All], False, False, False)',
        'before_state': before, 'after_state': after, 'native_return': returned,
        'verified': True, 'reset_seconds': (time.monotonic_ns()-began)/1e9,
        'reuse': {'mesh': True, 'factorization': None, 'basis': False, 'saved_answer': False},
        'reuse_allowed': {'mesh': True, 'factorization': True, 'basis': False, 'saved_answer': False},
        'factorization_observation': 'HasMatrixData records native matrix data, not LU-factor retention',
        'fresh_solve_evidence_pending': True}


def run(hfss, simir, built, setup, project_path, output_dir, source_binding, *, backend, policy):
    """Use only the caller's admitted Desktop/project and source-bound count."""
    request = simir['metadata']['canonical_design']['request']
    count = request.get('hfss_numerics', {}).get('resident_fresh_repeats', 0)
    mesh_policy = request.get('hfss_numerics', {}).get('resident_mesh_policy', 'rebuild')
    if not count:
        return {'scenario': 'resident_fresh', 'results': [], 'files': []}
    require(antenna_isolation.selected(simir) and type(count) is int and count > 0,
            'Missing explicit isolated resident request')
    from .material_assignment import verify_reopened_assignments
    from .mesh_operations import verify_reopened_mesh
    from .canonical_design import reopen_mesh_record, file_record
    from . import antenna_iteration_channel
    channel=antenna_iteration_channel.begin(simir,'resident_fresh',output_dir,
        actual_owner={'aedt_process_id':hfss.desktop_class.aedt_process_id,'grpc_port':hfss.desktop_class.port})
    rows = []; files = []; frames = {f['id']: f for f in simir['frames']}
    from .antenna_conductor_union import plan as union_plan, member_map
    union_nodes=member_map(union_plan(simir))
    for repeat in range(1, count+1):
        root = Path(output_dir)/('resident-fresh-%03d' % repeat)
        root.mkdir(exist_ok=False)
        record = {'schema': 'metaclaw.hfss-resident-fresh-result/1', 'repeat': repeat,
            'scenario': 'resident_fresh', 'mesh_policy': mesh_policy, 'status': 'running', 'scientifically_qualified': False,
            'session_process_id': hfss.desktop_class.aedt_process_id,
            'completed_analyze_calls_before': repeat, 'completed_analyze_calls_after': repeat}
        rows.append(record); began = time.monotonic_ns()
        try:
            prior_path = root/'before-reset-native.prof'
            returned = hfss.export_profile(setup.name, variation='', output_file=str(prior_path))
            require(Path(str(returned)).resolve() == prior_path.resolve() and prior_path.is_file(),
                    'Prior native profile export is missing')
            prior_profile = prior_path.read_text(encoding='latin-1')
            files.append(str(prior_path))
            record['reset'] = (clear_fields_retain_mesh(hfss, setup.name) if mesh_policy == 'retain_mesh_clear_fields'
                               else clear_solutions(hfss, setup.name))
            require(hfss.save_project() is True, 'Reset state could not be saved')
            record['readback'] = {
                'geometry': [backend.verify_node_geometry_readback(hfss, node, frames, simir,
                    simir['units']['length'], [hfss.modeler[name] for name in built['node_object_map'][node['id']]])
                    for node in simir['nodes'] if node['id'] not in union_nodes],
                'materials': verify_reopened_assignments(hfss.oproject, built['literal_material_assignments']),
                'mesh': verify_reopened_mesh(hfss.oproject, reopen_mesh_record(built)),
                'port': antenna_ports.verify(hfss, simir, built['node_object_map'], project_path,
                    phase='resident_after_solution_reset'),
                'power': antenna_power.verify(hfss, simir, built, project_path,
                    phase='resident_after_solution_reset')}
            if built.get('antenna_skin_mesh'):
                from .antenna_skin_mesh import verify_reopened
                record['readback']['skin_mesh'] = verify_reopened(hfss, built['antenna_skin_mesh'])
            record['preparation_seconds'] = (time.monotonic_ns()-began)/1e9
            errors = backend.solver_error_message_snapshot(hfss)
            solve = antenna_isolation.solve(hfss, setup, root, backend=backend, fresh_project=False,
                require_fresh_profile=True, prior_profile_text=prior_profile)
            record['solve'] = solve
            require(solve['native_matrix_sizes'] and (mesh_policy == 'retain_mesh_clear_fields' or any(
                row['phase'] == 'Initial Meshing' for row in solve['native_phase_times'])),
                'Repeated profile does not prove a fresh mesh and matrix solve')
            if mesh_policy == 'retain_mesh_clear_fields':
                record['after_solve_state'] = solution_state(hfss, setup.name)
                require(record['after_solve_state']['mesh'] and all(record['after_solve_state']['fields'].values()),
                        'Fresh native fields were not regenerated on the prepared mesh')
            record['completed_analyze_calls_after'] = repeat+1
            require(hfss.save_project() is True, 'Repeated solved state could not be saved')
            record['mesh_statistics'] = antenna_isolation.mesh_statistics(hfss, setup.name, root/'native-mesh-statistics.ms')
            record['convergence'] = backend.strict_convergence_evidence(setup, policy,
                backend.solver_message_delta(errors, backend.solver_error_message_snapshot(hfss)))
            extraction = time.monotonic_ns()
            rf_path = root/'resident-antenna-complex-rf.yaml'
            rf = antenna_rf.export(hfss, simir, setup.name, source_binding, rf_path, backend,
                power_context={'built': built, 'source': record['readback']['power']['source'], 'project_path': project_path})
            require(backend.solver_message_delta(errors, backend.solver_error_message_snapshot(hfss)) == [],
                    'Fresh native errors appeared during repeated solve or export')
            record.update(status='completed', extraction_seconds=(time.monotonic_ns()-extraction)/1e9,
                          rf_result=file_record(rf_path), normalized_power=rf['power'])
            record['project_definition'] = capture_project_definition(hfss, project_path, root/'project-definition.aedt')
            files.append(record['project_definition']['artifact']['path'])
            files.extend([solve['profile_path'], str(rf_path), rf['native_observation_path']])
            files.append(record['mesh_statistics']['path'])
            files.extend(r['raw_path'] for r in rf['power']['native_integrals'])
            files.extend(rf['power'].get('native_files',[]))
            files.extend(rf.get('port_field_observation', {}).get('native_files', []))
            files.extend(rf.get('above_port_field_observation', {}).get('native_files', []))
            files.extend(rf.get('below_port_field_observation', {}).get('native_files', []))
            files.extend(rf.get('native_power_diagnostic', {}).get('native_files', []))
            files.extend(rf.get('nested_vacuum_flux', {}).get('native_files', []))
            files.extend(rf.get('port_current_observation', {}).get('native_files', []))
            files.extend(rf.get('field_samples', {}).get('native_files', []))
        except BaseException as exc:
            record.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
            raise
        finally:
            record['total_seconds'] = (time.monotonic_ns()-began)/1e9
            record['timing_scope'] = 'resident reset, physical readback, meshing, solve, save and required extraction; host transfer separately charged'
            path = root/'resident-result.yaml'
            backend.write_json_create_once(path, record)
            files.append(str(path))
            antenna_iteration_channel.finish(channel,record,path,files)
            if channel is not None:files.extend(channel.files)
    return {'scenario': 'resident_fresh', 'results': rows, 'files': files,
        'configuration_frozen': True, 'geometry_transition': False,
        'qualification_required_for_each_result': True}
