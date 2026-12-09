"""Ordered fixed-geometry fresh solves in one already admitted owned Desktop.

Each changed geometry receives a new native project, full physical readback,
fresh mesh and matrix solve, and its own original required exports. The parent
lifecycle exclusively owns admission, process monitoring and Desktop cleanup.
"""
from __future__ import annotations

from pathlib import Path
import time

from . import antenna_batch_solve, antenna_isolation, antenna_power, antenna_ports, antenna_rf, antenna_skin_mesh

BATCH_PHASE = 'transition_batch_reopened_after_solve'
RESIDENT_ROUTE = 'resident_isolated_analyze'
BATCH_ROUTE = 'owned_batch'


def require(ok, message):
    if not ok:
        raise ValueError('HFSS fixed geometry transition: ' + message)


PATCH_WORKLOADS=('T1','T21')


def patch_workload(numerics):
    """Explicit frozen patch workload named by the declared common field contract.

    The declared field request carries the frozen contract identity
    (``...:T1:...`` or ``...:T21:...``) and must equal that frozen contract
    exactly. T21 additionally requires the explicit 57/60/63 GHz power anchors;
    T1 keeps the default native power roster. No other workload exists and
    nothing is inferred from an array length, so a T1 result can never be
    relabelled T21 or the reverse.
    """
    from metaclaw_core.patch_eng_v2_contract import field_contract
    samples=numerics.get('field_samples')
    require(isinstance(samples,dict),'Declared patch edit family requires the common T1 or T21 field contract')
    contracts={workload:field_contract(workload) for workload in PATCH_WORKLOADS}
    selected=[w for w,fc in contracts.items() if samples.get('output_contract_id')==fc['output_contract_id']]
    require(len(selected)==1,'Declared patch edit family requires the common T1 or T21 field contract identity')
    workload=selected[0];expected=contracts[workload]
    require(samples==expected['hfss_request'],
            'Declared patch edit family requires the exact frozen '+workload+' common field contract')
    if workload=='T21':
        require(numerics.get('power_frequencies_hz')==expected['power_frequencies_hz'],
                'T21 patch edits require the explicit 57/60/63 GHz power anchors')
    else:
        require('power_frequencies_hz' not in numerics,'T1 patch edits keep the default native power roster')
    return workload,expected


def validate_requests(scene, candidate, declared, numerics):
    """Closed edit scope shared by host lowering and the captured native worker."""
    from copy import deepcopy
    from metaclaw_core.antenna_scene import validate_scene, validate_candidate
    require(isinstance(declared,list) and declared and numerics.get('execution_policy')=='isolated_readonly_dso_v1'
            and 'retained_export' not in numerics and 'resident_fresh_repeats' not in numerics,
            'One isolated fresh transition roster required')
    policy=numerics.get('geometry_transition_policy','fixed_roster_bounds_v1')
    require(policy in ('fixed_roster_bounds_v1','patch_eng_v2_copper_tiles_v1'),'Unknown geometry transition policy')
    roster_edit=policy=='patch_eng_v2_copper_tiles_v1'
    # Arbitrary bounds edits keep their single 60 GHz default; the declared patch
    # family follows its explicitly named frozen workload roster exactly.
    workload=None;expected_rf=[60e9]
    if roster_edit:
        require(numerics.get('copper_union')=='face_connected_v1' and numerics.get('conductor_model','volume') in ('volume','surface_impedance')
                and candidate['conductor_ids']==[], 'Copper-roster edits require explicit united fixed finite-conductivity solids')
        from metaclaw_core.patch_eng_v2_contract import build_scene
        workload,expected=patch_workload(numerics);expected_rf=list(expected['frequencies_hz'])
        require(scene==build_scene(candidate['id'],workload=workload),
                'Declared patch edit family required: scene is not the frozen '+workload+' design')
    # Owned batch resources accompany a transition roster only for the explicit
    # patch copper-roster family; arbitrary bounds topology edits stay resident-only.
    require('batch_resources' not in numerics or roster_edit,
            'Owned batch transitions admit only the declared patch copper-roster family')
    protected={ident for p in scene['ports'] for key in ('positive_conductor_ids','negative_conductor_ids') for ident in p[key]}
    original_contacts={c['id']:c for c in scene['conductors'] if c['id'] in protected}
    original_materials={c['material_id'] for c in scene['conductors']}
    def invariant(value):
        value=deepcopy(value)
        for key in ('id','name','revision'):value.pop(key,None)
        for c in value['conductors']:
            require(c.get('kind')=='solid' and c.get('constitutive_model')=='finite_conductivity','Only finite conductor boxes may change')
            if roster_edit:require(c['role']=='fixed' and c['material_id'] in original_materials,'Roster edits require existing fixed copper laws')
            c.pop('bounds_m')
        if roster_edit:value.pop('conductors')
        return value
    original=invariant(scene);seen=set();result=[]
    for item in declared:
        require(isinstance(item,dict) and set(item)=={'id','scene','candidate'},'Invalid transition shape')
        require(isinstance(item['id'],str) and item['id'] and item['id'] not in seen,'Repeated or empty transition ID')
        seen.add(item['id']);target=validate_scene(item['scene']);chosen=validate_candidate(target,item['candidate'])
        require(invariant(target)==original and target['frequencies_hz']==expected_rf,'Transition physical source changed')
        if roster_edit:
            require(chosen['conductor_ids']==[] and chosen['id']==item['id'],'Explicit fixed-copper edit identity required')
            require(target==build_scene(chosen['id'],workload=workload),'Copper edit is outside the declared patch family')
            require({c['id']:c for c in target['conductors'] if c['id'] in protected}==original_contacts,
                    'Port-contact conductors must remain exactly unchanged')
        else:require(chosen==candidate,'Transition candidate topology changed')
        result.append({'id':item['id'],'scene':target,'candidate':chosen})
    return result


def cases(simir):
    roster = simir.get('metadata', {}).get('antenna_fixed_geometry_transitions')
    if roster is None: return []
    request = simir['metadata']['canonical_design']['request']
    declared=request['hfss_transitions'];numerics=request['hfss_numerics']
    require(validate_requests(request['scene'],request['candidate'],declared,numerics)==declared,
            'Transition declared source is not canonical')
    require(roster.get('schema') == 'metaclaw.hfss-fixed-geometry-roster/1'
            and len(roster.get('cases', [])) == len(declared), 'Compiled transition roster differs')
    for expected, row in zip(declared, roster['cases']):
        target = row['simir']['metadata']['canonical_design']['request']
        require(row['id'] == expected['id'] and target['scene'] == expected['scene']
                and target['candidate'] == expected['candidate']
                and target['hfss_numerics'] == request['hfss_numerics']
                and target.get('hfss_setup') == request.get('hfss_setup')
                and 'hfss_transitions' not in target and antenna_isolation.selected(row['simir']),
                'Transition request, numerical policy or physical source differs')
    return roster['cases']


def batch_binding(simir, roster, *, bound_runtime, ownership, protected):
    """Owned batch controls shared by the primary request and every compiled case.

    Returns None for the resident Analyze route. When the primary request
    declares batch resources, every case must carry the identical controls and
    the caller must hand over the exact owned runtime binding, process
    ownership and protected inventory that the primary batch solve used.
    """
    primary = antenna_batch_solve.selected(simir)
    specs = [antenna_batch_solve.selected(case['simir']) for case in roster]
    if primary is None:
        require(all(spec is None for spec in specs), 'Transition cases cannot add batch resources')
        return None
    require(all(spec == primary for spec in specs), 'Transition batch resources differ from the primary request')
    require(isinstance(bound_runtime, dict) and isinstance(ownership, dict) and isinstance(protected, list),
            'Batch transitions require the exact owned runtime binding, process ownership and protected inventory')
    return primary


def run(desktop, primary_hfss, simir, output_dir, input_dir, *, backend, hfss_factory,
        bound_runtime=None, ownership=None, protected=None,canonical_sequence=None):
    canonical_started=None
    if canonical_sequence is not None:
        # Charge shared transition admission and closing the prior owned project
        # to the first edit; nothing design-specific happens before dispatch.
        canonical_sequence.begin(1,simir['metadata']['antenna_fixed_geometry_transitions']['cases'][0]
            ['simir']['metadata']['canonical_design']['request'])
        canonical_started=time.monotonic_ns()
    roster = cases(simir)
    if not roster:
        return {'scenario': 'fixed_geometry_transition', 'results': [], 'files': []}
    batch = batch_binding(simir, roster, bound_runtime=bound_runtime, ownership=ownership, protected=protected)
    route = RESIDENT_ROUTE if batch is None else BATCH_ROUTE
    first_began = canonical_started if canonical_started is not None else time.monotonic_ns()
    from .workflow import build_one
    from .canonical_design import reopen_mesh_record, file_record, s11_source_binding
    from .material_assignment import verify_reopened_assignments
    from .mesh_operations import verify_reopened_mesh
    root = Path(output_dir); rows = []; files = []
    pid = desktop.aedt_process_id; port = primary_hfss.desktop_class.port
    original_project = str(primary_hfss.oproject.GetName())
    require(primary_hfss.desktop_class.aedt_process_id == pid
            and list(desktop.odesktop.GetProjectList()) == [original_project],
            'Caller does not own the single active project')
    from . import antenna_iteration_channel
    channel=antenna_iteration_channel.begin(simir,'changed_geometry',output_dir,
        actual_owner={'aedt_process_id':pid,'grpc_port':port})
    require(primary_hfss.save_project() is True, 'Primary solved project cannot be saved')
    desktop.odesktop.CloseProject(original_project)
    require(list(desktop.odesktop.GetProjectList()) == [], 'Primary owned project did not close')
    for index, case in enumerate(roster, 1):
        if canonical_sequence is not None and index>1:
            canonical_sequence.begin(index,case['simir']['metadata']['canonical_design']['request'])
        began = first_began if index == 1 else time.monotonic_ns()
        target = case['simir']; request = target['metadata']['canonical_design']['request']
        folder = root / ('fixed-transition-%03d' % index); folder.mkdir(exist_ok=False)
        project_folder = folder/'project'; project_folder.mkdir()
        project_path = project_folder/('Transition%03d.aedt' % index)
        backend.require_windows_result_path_budget(project_path, design_name='HFSSDesign1')
        backend.write_json_create_once(folder/'source-simir.yaml', target)
        record = {'schema': 'metaclaw.hfss-fixed-geometry-result/1', 'case_id': case['id'],
            'case_index': index, 'scenario': 'fixed_geometry_transition', 'status': 'running',
            'scene': request['scene'], 'candidate': request['candidate'],
            'session_process_id': pid, 'completed_analyze_calls_before': index,
            'completed_analyze_calls_after': index, 'scientifically_qualified': False,
            'solve_route': route,
            'reuse': {'desktop': True, 'mesh': False, 'factorization': False, 'basis': False, 'saved_answer': False}}
        if batch is not None:
            record['batch_resources'] = batch
        rows.append(record)
        try:
            def connect():
                app = hfss_factory(version='2024.2', project=project_path.stem, design='HFSSDesign1',
                    solution_type='DrivenModal', new_desktop=False, non_graphical=True,
                    close_on_exit=False, machine='127.0.0.1', port=port, aedt_process_id=pid)
                require(app.desktop_class.aedt_process_id == pid and app.desktop_class.port == port,
                        'Transition attached outside the owned Desktop')
                return app
            def native_roster(app):
                boundary_setup = app.odesign.GetModule('BoundarySetup')
                return {'objects': sorted(app.modeler.object_names),
                        'excitations': list(boundary_setup.GetExcitations()),
                        'boundaries': list(boundary_setup.GetBoundaries())}
            def verify_setup_roster(app):
                analysis = app.odesign.GetModule('AnalysisSetup')
                require(list(analysis.GetSetups()) == ['study_design']
                        and list(analysis.GetSweeps('study_design')) == ['DesignSweep'], 'Transition setup roster differs')
            require(list(desktop.odesktop.GetProjectList()) == [], 'Unexpected project before transition')
            hfss = connect()
            built = build_one(hfss, target, input_dir, project_path, backend=backend)
            record['construction'] = built
            require(built.get('accepted') is True, 'Transition construction failed')
            before = native_roster(hfss)
            desktop.odesktop.CloseProject(project_path.stem)
            require(list(desktop.odesktop.GetProjectList()) == [], 'Transition save/reopen did not close')
            require(desktop.odesktop.OpenProject(str(project_path)) is not None, 'Saved transition cannot reopen')
            hfss = connect()
            require(native_roster(hfss) == before, 'Reopened transition native object/source/boundary roster differs')
            frames = {row['id']: row for row in target['frames']}
            from .antenna_conductor_union import plan as union_plan, member_map
            union_nodes=member_map(union_plan(target))
            def physical_readback(app, phase):
                value = {'geometry': [backend.verify_node_geometry_readback(app, node, frames, target,
                        target['units']['length'], [app.modeler[name] for name in built['node_object_map'][node['id']]])
                        for node in target['nodes'] if node['id'] not in union_nodes],
                    'materials': verify_reopened_assignments(app.oproject, built['literal_material_assignments']),
                    'mesh': verify_reopened_mesh(app.oproject, reopen_mesh_record(built)),
                    'antenna_ports': antenna_ports.verify(app, target, built['node_object_map'], project_path, phase=phase),
                    'antenna_power': antenna_power.verify(app, target, built, project_path, phase=phase)}
                if built.get('antenna_skin_mesh'):
                    value['antenna_skin_mesh'] = antenna_skin_mesh.verify_reopened(app, built['antenna_skin_mesh'])
                return value
            readback = physical_readback(hfss, 'transition_reopened_before_solve')
            readback['exact_frequency_sweep'] = antenna_rf.verify_saved_sweep(project_path, request['scene']['frequencies_hz'])
            record['native_reopen'] = readback
            verify_setup_roster(hfss)
            setup = hfss.get_setup('study_design'); study = target['studies'][0]
            require(setup is not None and setup.name == study['id'], 'Transition setup is missing')
            policy = backend.setup_evidence_policy_spec(study)
            require(policy.get('valid') is True, 'Transition convergence policy is invalid')
            record['preparation_seconds'] = (time.monotonic_ns()-began)/1e9
            errors = backend.solver_error_message_snapshot(hfss)
            # Source evidence that drives extraction: the resident route keeps its
            # pre-solve readback of the same open project; the batch route must
            # use the readback of the project reopened after the contained solve.
            sources = before['excitations']; power_source = readback['antenna_power']['source']
            if batch is None:
                solve = antenna_isolation.solve(hfss, setup, folder, backend=backend, require_fresh_profile=True)
            else:
                # The owned project is closed, solved by the exact contained native
                # child and reopened in this same Desktop; the returned app is the
                # only handle used afterwards. Full batch startup, license wait,
                # solve and process exit are charged to this case.
                hfss, setup, solve = antenna_batch_solve.run(hfss, desktop, setup, target, project_path, folder,
                    bound_runtime=bound_runtime, backend=backend, ownership=ownership, protected=protected,
                    hfss_factory=hfss_factory)
                require(hfss.desktop_class.aedt_process_id == pid and hfss.desktop_class.port == port,
                        'Batch result reopened outside the owned Desktop')
                require(list(desktop.odesktop.GetProjectList()) == [project_path.stem],
                        'Batch reopen left an unexpected project roster')
                require(setup is not None and setup.name == study['id'], 'Batch transition setup is missing after reopen')
                require(solve.get('native_batch_completed') is True and solve.get('fresh_solve_performed') is True
                        and solve.get('requested_cores') == batch['cores'] and solve.get('requested_gpus') == batch['gpus']
                        and solve.get('matrix_solve_core_counts')
                        and all(count == batch['cores'] for count in solve['matrix_solve_core_counts']),
                        'Batch transition allocation evidence differs from the declared resources')
                after = native_roster(hfss)
                require(after == before, 'Batch-reopened transition native object/source/boundary roster differs')
                verify_setup_roster(hfss)
                record['batch_reopen'] = physical_readback(hfss, BATCH_PHASE)
                sources = after['excitations']; power_source = record['batch_reopen']['antenna_power']['source']
            record['solve'] = solve
            require(solve['native_matrix_sizes'] and any(row['phase'] == 'Initial Meshing'
                for row in solve['native_phase_times']), 'Transition lacks new meshing and matrix solve')
            record['completed_analyze_calls_after'] = index+1
            require(hfss.save_project() is True, 'Transition solved state cannot be saved')
            record['solved_project'] = file_record(project_path)
            record['mesh_statistics'] = antenna_isolation.mesh_statistics(hfss, setup.name, folder/'native-mesh-statistics.ms')
            record['convergence'] = backend.strict_convergence_evidence(setup, policy,
                backend.solver_message_delta(errors, backend.solver_error_message_snapshot(hfss)))
            extraction = time.monotonic_ns(); rf_path = folder/'transition-antenna-complex-rf.yaml'
            source = s11_source_binding('antenna_scene', sources)
            rf = antenna_rf.export(hfss, target, setup.name, source, rf_path, backend,
                power_context={'built': built, 'source': power_source, 'project_path': project_path})
            require(backend.solver_message_delta(errors, backend.solver_error_message_snapshot(hfss)) == [],
                    'Fresh native errors appeared during transition')
            record.update(status='completed', extraction_seconds=(time.monotonic_ns()-extraction)/1e9,
                rf_result=file_record(rf_path), power=rf['power'])
            files.extend([str(folder/'source-simir.yaml'), str(project_path), str(rf_path),
                solve['profile_path'], record['mesh_statistics']['path'], rf['native_observation_path']])
            if batch is not None:
                # Containment, native logs, profile and closure record of this case's batch.
                files.extend(path for path in solve['files'] if path not in files)
            files.extend(row['raw_path'] for row in rf['power']['native_integrals'])
            files.extend(rf['power'].get('native_files',[]))
            files.extend(rf.get('port_field_observation', {}).get('native_files', []))
            files.extend(rf.get('above_port_field_observation', {}).get('native_files', []))
            files.extend(rf.get('below_port_field_observation', {}).get('native_files', []))
            files.extend(rf.get('native_power_diagnostic', {}).get('native_files', []))
            files.extend(rf.get('nested_vacuum_flux', {}).get('native_files', []))
            files.extend(rf.get('port_current_observation', {}).get('native_files', []))
            files.extend(rf.get('field_samples', {}).get('native_files', []))
            require(hfss.save_project() is True, 'Transition final save failed')
            record['solved_project'] = file_record(project_path)
            desktop.odesktop.CloseProject(project_path.stem)
            require(list(desktop.odesktop.GetProjectList()) == [], 'Completed owned transition did not close')
        except BaseException as exc:
            record.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
            raise
        finally:
            record['total_seconds'] = (time.monotonic_ns()-began)/1e9
            record['timing_scope'] = ('resident new-project construction, save/reopen/readback, full mesh/solve, required extraction and project close; admission/startup/output transfer separately charged'
                if batch is None else
                'resident new-project construction, save/reopen/readback, contained batch process startup, project load, license wait, native solve and process exit, owned reopen/readback, required extraction and project close; admission/startup/output transfer separately charged')
            path = folder/'transition-result.yaml'; backend.write_json_create_once(path, record); files.append(str(path))
            antenna_iteration_channel.finish(channel,record,path,files)
            if channel is not None:files.extend(channel.files)
            if canonical_sequence is not None and record['status']=='completed':
                canonical_sequence.finish(index,transition=record,files=files)
    return {'scenario': 'fixed_geometry_transition', 'results': rows, 'files': files,
        'solve_route': route, 'batch_resources': batch,
        'configuration_frozen': True, 'qualification_required_for_each_result': True}
