"""Conditional retained-mesh adaptive continuation on an owned copied solution.

The primary retained extraction stays Analyze-free and keeps its original
analysis owner. This separately typed auxiliary control raises only the saved
MinimumPasses, proves the pre-existing mesh survives exactly through that edit
and a save/reopen, runs one contained batch Analyze at its own declared cores,
separates that invocation from retained profile history and exports the
continued result beside the untouched baseline. It confers no production
fresh-solve receipt, benchmark timing or convergence claim and never edits the
original project.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import time
import traceback

from . import antenna_algebraic_diagnostic as algebraic
from . import antenna_batch_solve as batch
from . import (antenna_isolation, antenna_power, antenna_ports, antenna_recovery, antenna_resident, antenna_rf,
    antenna_trace_rank, data_protocol)

KEY = 'adaptive_continuation'
SCHEMA = 'metaclaw.hfss-retained-adaptive-continuation/1'
RECORD_SCHEMA = 'metaclaw.hfss-adaptive-continuation/1'
BASELINE_SCHEMA = 'metaclaw.hfss-current-copy-baseline/1'
FIELDS = frozenset({'schema', 'analysis_owner_run_id', 'source_design', 'setup', 'baseline_solution',
    'expected_donor_last_pass', 'expected_donor_tetrahedra', 'expected_donor_unknowns', 'minimum_passes',
    'maximum_fresh_analyze_calls', 'revert_to_initial_mesh', 'batch_resources'})
# No other auxiliary native work and no fresh-only route may share the copy.
CONFLICTS = frozenset({'trace_rank_diagnostic', 'mesh_only_diagnostic', 'algebraic_diagnostic', 'complex_vector_probe',
    'resident_fresh_repeats', 'resident_mesh_policy', 'iteration_channel', 'canonical_iteration_sequence'})
# Documented v242 convergence export table (metaclaw_hfss.batch fixtures).
CONVERGENCE_HEADER = 'Pass Number|Solved Elements|Max Mag. Delta S|'
_CONVERGENCE_ROW = re.compile(r'\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(N/A|NaN|[0-9.eE+-]+)\s*\|\s*')
_ADAPTIVE_PASS = re.compile(r'^\s*Adaptive Pass\s+(\d+)\s', re.M)
# Native task label of every row reporting a tetrahedra count (Mesh, Manual
# Refine, Port Adapt, Adaptive Refine, Simulation Setup, Matrix Assembly, ...).
_TETRAHEDRA_ROW = re.compile(r'^\s*([A-Za-z][A-Za-z ]*?)\s{2,}.*?\bTetrahedra:\s*(\d+)', re.M)


def tetrahedra_rows(raw):
    """Labelled native tetrahedra rows, retained for diagnosis of any rejection."""
    return [{'task': label.strip(), 'tetrahedra': int(count)} for label, count in _TETRAHEDRA_ROW.findall(raw)]


def require(ok, message):
    if not ok:
        raise ValueError('HFSS adaptive continuation: ' + message)


def _positive_int(value):
    return type(value) is int and value > 0


def controls(value):
    """Closed typed schema; the batch resources reuse the exact owned batch contract."""
    require(isinstance(value, dict) and set(value) == FIELDS, 'Unknown or missing typed adaptive-continuation field')
    require(value['schema'] == SCHEMA, 'Unknown adaptive-continuation schema')
    require(isinstance(value['analysis_owner_run_id'], str) and bool(value['analysis_owner_run_id'].strip()),
        'An explicit original analysis owner is required')
    require(value['source_design'] == 'HFSSDesign1' and value['setup'] == 'study_design'
        and value['baseline_solution'] == 'study_design : LastAdaptive',
        'Typed control requires the retained primary design, setup and LastAdaptive baseline')
    require(all(_positive_int(value[key]) for key in ('expected_donor_last_pass', 'expected_donor_tetrahedra',
        'expected_donor_unknowns', 'minimum_passes')), 'Expected donor facts and minimum passes must be positive integers')
    require(value['minimum_passes'] > value['expected_donor_last_pass'],
        'Continuation must demand at least one pass beyond the donor last pass')
    require(type(value['maximum_fresh_analyze_calls']) is int and value['maximum_fresh_analyze_calls'] == 1,
        'Exactly one auxiliary fresh Analyze is admitted')
    require(value['revert_to_initial_mesh'] is False, 'Continuation never reverts to the initial mesh')
    out = deepcopy(value)
    out['batch_resources'] = batch.controls(value['batch_resources'])
    return out


def selected(simir):
    """The validated control, or None when the request declares none."""
    design = simir.get('metadata', {}).get('canonical_design', {})
    numerics = design.get('request', {}).get('hfss_numerics', {})
    if design.get('kind') != 'antenna_scene' or KEY not in numerics:
        return None
    retained = numerics.get('retained_export')
    require(isinstance(retained, dict) and retained.get('action') == 'reopen_existing_solution_only',
        'Adaptive continuation requires the ordinary retained-solution recovery of a closed original')
    require(antenna_isolation.selected(simir), 'Adaptive continuation requires owned read-only isolation')
    require(not CONFLICTS.intersection(numerics), 'Adaptive continuation admits no other auxiliary native work or fresh route')
    require('radiation_flux_box' in numerics, 'Independent closed-box radiation extraction is required')
    return controls(numerics[KEY])


def donor_binding(spec, original, report):
    """Bind the control's expected donor facts to the bound original run.

    The facts are never trusted by themselves: the original report's own
    profile observations must agree here, and the copied project's native
    profile, convergence and mesh readbacks must agree again before Analyze.
    The original numerical request identity is compared elsewhere and is not
    altered by the separately declared auxiliary batch request.
    """
    require(report.get('plan', {}).get('run_id') == spec['analysis_owner_run_id'],
        'Typed control names a different original analysis owner')
    require(report.get('status') == 'completed' and report.get('success') is True,
        'Continuation requires a completed original with its complete solved results')
    solves = report.get('setups', [])
    require(len(solves) == 1 and isinstance(solves[0].get('resource_solve'), dict), 'Original run must record one native solve')
    solve = solves[0]['resource_solve']
    tetrahedra, sizes = solve.get('native_tetrahedra_counts'), solve.get('native_matrix_sizes')
    require(isinstance(tetrahedra, list) and bool(tetrahedra) and isinstance(sizes, list) and bool(sizes)
        and tetrahedra[-1] == spec['expected_donor_tetrahedra'] and sizes[-1] == spec['expected_donor_unknowns'],
        'Original profile final tetrahedra/unknowns differ from the expected donor facts')
    donor = deepcopy(original['metadata']['canonical_design']['request']['hfss_numerics'].get('batch_resources'))
    if donor is not None:
        require(solve.get('requested_cores') == donor['cores'], 'Original batch request cores differ from its own native record')
    return {'verified': True, 'original_run_id': report['plan']['run_id'],
        'original_batch_resources': donor, 'original_requested_cores': solve.get('requested_cores'),
        'original_final_tetrahedra': tetrahedra[-1], 'original_final_unknowns': sizes[-1],
        'original_profile_path': solve.get('profile_path'),
        'continuation_batch_resources': deepcopy(spec['batch_resources']),
        'expected_donor_last_pass': spec['expected_donor_last_pass'],
        'last_pass_binding': 'native profile and convergence readback of the copied project before Analyze',
        'original_numerical_identity_changed': False}


def _saved_int(assignments, key):
    value = assignments.get(key)
    require(isinstance(value, str) and re.fullmatch(r'\d+', value) is not None, 'Saved native ' + key + ' is not an explicit integer')
    return int(value)


def verify_setup(before, after, spec):
    """Only MinimumPasses may change, to the typed value, within the saved MaximumPasses."""
    a, b = deepcopy(before), deepcopy(after)
    aa, bb = a['assignments'], b['assignments']
    require(_saved_int(aa, 'MinimumPasses') < spec['minimum_passes'] == _saved_int(bb, 'MinimumPasses'),
        'Saved native MinimumPasses does not move from the donor value to the typed control')
    require(_saved_int(bb, 'MaximumPasses') >= spec['minimum_passes'], 'Saved MaximumPasses is below the requested minimum passes')
    a['assignments'] = {key: value for key, value in aa.items() if key != 'MinimumPasses'}
    b['assignments'] = {key: value for key, value in bb.items() if key != 'MinimumPasses'}
    require(a == b, 'A setup property other than MinimumPasses changed')
    return {'verified': True, 'changed_properties': ['MinimumPasses'],
        'original_minimum_passes': aa['MinimumPasses'], 'minimum_passes': bb['MinimumPasses'],
        'native_assignments': bb, 'unchanged_other_setup_properties': True,
        'meaning': 'Raised native minimum passes on the retained mesh; not a convergence claim'}


def parse_convergence(raw):
    """Native adaptive-pass table rows in the documented v242 export layout."""
    lines = raw.splitlines()
    headers = [index for index, line in enumerate(lines) if line.strip() == CONVERGENCE_HEADER]
    require(len(headers) == 1, 'Native convergence export lacks one adaptive-pass table header')
    rows = []
    for line in lines[headers[0] + 1:]:
        if not line.strip():
            if rows:
                break
            continue
        match = _CONVERGENCE_ROW.fullmatch(line)
        require(match is not None, 'Native adaptive-pass table contains a malformed row')
        rows.append({'pass': int(match[1]), 'solved_elements': int(match[2]),
            'max_mag_delta_s': None if match[3] == 'N/A' else match[3]})
    require(bool(rows) and all(b['pass'] > a['pass'] for a, b in zip(rows, rows[1:]))
        and all(row['solved_elements'] > 0 for row in rows), 'Native convergence table lacks increasing adaptive pass rows')
    completed = re.findall(r'^\s*Completed\s*:\s*(\d+)\s*$', raw, re.M)
    require(len(completed) == 1 and int(completed[0]) == len(rows), 'Native completed pass count disagrees with its table')
    return {'passes': rows, 'pass_count': len(rows), 'last_pass': rows[-1]['pass'],
        'last_solved_elements': rows[-1]['solved_elements'], 'completed': int(completed[0])}


def convergence_passes(hfss, path):
    path = Path(path)
    require(not path.exists(), 'Native convergence target already exists')
    returned = hfss.export_convergence('study_design', variations='', output_file=str(path))
    require(Path(str(returned)).resolve() == path.resolve() and path.is_file()
        and 0 < path.stat().st_size <= 32 * 1024 * 1024, 'Native convergence export missing')
    return dict(parse_convergence(path.read_text(encoding='latin-1')), path=str(path))


def pass_lineage(before, after, spec):
    """The retained passes must stay the exact prefix; added rows are recorded as observed."""
    old, new = before['passes'], after['passes']
    require(bool(old) and old[-1]['pass'] == spec['expected_donor_last_pass'],
        'Retained convergence last pass differs from the expected donor facts')
    require(len(new) > len(old), 'No additional adaptive pass was recorded by the continuation')
    require(new[:len(old)] == old,
        'Retained adaptive-pass history is not the exact prefix of the continued table; pass lineage unproven')
    added = new[len(old):]
    require(all(row['solved_elements'] > old[-1]['solved_elements'] for row in added),
        'Continuation pass did not refine the retained mesh')
    require(len(new) >= spec['minimum_passes'], 'Continued table has fewer passes than the raised native minimum')
    return {'verified': True, 'retained_passes': old, 'added_passes': added,
        'actual_added_pass_numbers': [row['pass'] for row in added], 'numbering_assumed': False,
        'total_passes': len(new),
        'interpretation': 'Native pass lineage on the retained mesh; no convergence or accuracy claim'}


def profile_history(raw, donor):
    """The retained original profile exported from the copy before any new work."""
    observed = antenna_isolation.profile_observations(raw)
    passes = [int(value) for value in _ADAPTIVE_PASS.findall(raw)]
    require(bool(observed['native_tetrahedra_counts']) and bool(observed['native_matrix_sizes']),
        'Retained original profile reports no tetrahedra or matrix size')
    record = {'adaptive_pass_numbers': passes, 'final_tetrahedra': observed['native_tetrahedra_counts'][-1],
        'final_matrix_size': observed['native_matrix_sizes'][-1], 'observed_core_counts': observed['observed_core_counts'],
        'native_terminal': observed['native_terminal'], 'native_phase_times': observed['native_phase_times'],
        'tetrahedra_rows': tetrahedra_rows(raw),
        'label': 'original history retained verbatim at its own cores; never counted as current work'}
    if donor is not None:
        record['matrix_allocation'] = batch.matrix_allocations(raw, donor['cores'])
    return record


def invocation_evidence(current, spec, history):
    """Only the current invocation's rows; it must solve a finer mesh than the retained donor."""
    observed = antenna_isolation.profile_observations(current)
    passes = [int(value) for value in _ADAPTIVE_PASS.findall(current)]
    tetrahedra, sizes = observed['native_tetrahedra_counts'], observed['native_matrix_sizes']
    require(bool(passes), 'Current invocation records no adaptive pass')
    require(bool(tetrahedra) and bool(sizes), 'Current invocation reports no tetrahedra or matrix size')
    require(min(tetrahedra) >= spec['expected_donor_tetrahedra'] and max(tetrahedra) > spec['expected_donor_tetrahedra'],
        'Current invocation did not refine the retained donor mesh or regenerated a coarser mesh')
    require(min(sizes) >= spec['expected_donor_unknowns'] and max(sizes) > spec['expected_donor_unknowns'],
        'Current invocation matrix sizes do not continue from the retained donor unknowns')
    return {'adaptive_pass_numbers': passes, 'tetrahedra_counts': tetrahedra, 'matrix_sizes': sizes,
        'tetrahedra_rows': tetrahedra_rows(current),
        'donor_final_tetrahedra': spec['expected_donor_tetrahedra'], 'donor_final_unknowns': spec['expected_donor_unknowns'],
        'initial_meshing_rows': len(re.findall(r'^\s*Initial Meshing\s', current, re.M)),
        'native_phase_times': observed['native_phase_times'], 'native_terminal': observed['native_terminal'],
        'historical_pass_numbers': history['adaptive_pass_numbers'], 'retained_history_rows_counted': False,
        'refined_mesh_observed': True, 'numbering_assumed': False}


def mesh_refinement(original, after):
    """The continued complete mesh must carry more native elements than the retained one."""
    before, now = original['exported_element_count'], after['exported_element_count']
    require(now > before, 'Continuation left the complete mesh no finer than the retained original')
    return {'verified': True, 'elements_before': before, 'elements_after': now, 'identical_to_original': False,
        'comparison': 'Exact native element totals of complete volume exports; the original export is retained unchanged'}


def reopen_owned_copy(hfss, desktop, hfss_factory, project, ownership):
    """Close and reopen the owned copy in the same owned Desktop; never the original project."""
    name = str(hfss.oproject.GetName())
    desktop.odesktop.CloseProject(name)
    require(name not in list(desktop.odesktop.GetProjectList()), 'Owned copy remains open')
    reopened = desktop.odesktop.OpenProject(str(project))
    require(reopened is not None and str(reopened.GetName()) == name, 'Owned copy reopen failed')
    hfss = hfss_factory(version='2024.2', project=name, design='HFSSDesign1', new_desktop=False, non_graphical=True,
        close_on_exit=False, machine='127.0.0.1', port=desktop.port, aedt_process_id=desktop.aedt_process_id)
    require(hfss.desktop_class.aedt_process_id == ownership['process']['process_id'],
        'Owned copy reopened outside the original owned Desktop')
    return hfss


def baseline_result(retained_result, built, root, request, source):
    """The current copy's own retained extraction is the baseline; never an older saved answer."""
    require(isinstance(retained_result, dict) and set(retained_result) == {'schema', 'analysis_owner_run_id', 'native_rf_path'}
        and retained_result['schema'] == BASELINE_SCHEMA
        and retained_result['analysis_owner_run_id'] == built['original_native_run_id'],
        'Current-copy baseline has a different original analysis owner')
    path = Path(retained_result['native_rf_path']).resolve()
    require(path == Path(root).parent.resolve() / 'antenna-complex-rf.yaml' and path.is_file() and not path.is_symlink(),
        'Baseline RF must be the current owned copy export, not an older saved answer')
    rf = data_protocol.loads(path.read_bytes())
    algebraic.required_result(rf, request, source)
    files = [str(path), rf['native_observation_path']] + list(rf['power'].get('native_files', []))
    files.extend(item['raw_path'] for item in rf['power']['native_integrals'])
    for item in files:
        file = Path(item)
        require(file.is_file() and not file.is_symlink() and file.resolve().is_relative_to(Path(root).parent.resolve()),
            'Retained baseline raw evidence is missing or outside the current owned export root')
    return {'analysis_owner_run_id': built['original_native_run_id'], 'rf_result_path': str(path),
        's11': rf['s11'], 'impedance_ohm': rf['impedance_ohm'], 'power': rf['power'], 'files': files,
        'fresh_analyze_calls': 0, 'baseline_scope': 'current owned-copy extraction of the retained original solution'}


def _closure(power):
    radiated, copper, dielectric, accepted = (power[key][0] for key in
        ('radiated_power_w', 'copper_loss_w', 'dielectric_loss_w', 'accepted_power_w'))
    return {'accepted_power_w': accepted, 'independent_sum_w': radiated + copper + dielectric,
        'residual_w': accepted - (radiated + copper + dielectric),
        'meaning': 'Residual of independently extracted powers; no power is derived from a balance remainder'}


def run(hfss, desktop, simir, built, setup, project_path, output_dir, source_binding, *, backend, bound_runtime,
        ownership, protected, hfss_factory, run_id, retained_result):
    """One auxiliary continuation in the owned copy; returns the live handle and its record."""
    request = simir['metadata']['canonical_design']['request']
    spec = selected(simir)
    require(spec is not None, 'Adaptive continuation request absent')
    lineage = built.get('retained_copy_lineage', {})
    project = Path(project_path).resolve()
    require(request['scene']['frequencies_hz'] == [60e9] and hfss.design_name == 'HFSSDesign1'
        and setup.name == 'study_design' and lineage.get('create_only_copy_observed') is True
        and lineage.get('fresh_solve_performed') is False
        and isinstance(built.get('original_native_run_id'), str) and bool(built['original_native_run_id'])
        and lineage.get('original_native_run_id') == built['original_native_run_id']
        and Path(lineage['owned_copy_path']).resolve() == project
        and Path(lineage['original_project_path']).resolve() != project,
        'Exact 60GHz distinct owned retained project copy required')
    require(spec['analysis_owner_run_id'] == built['original_native_run_id'],
        'Typed control differs from the original retained solve owner')
    require(isinstance(run_id, str) and bool(run_id) and run_id != built['original_native_run_id'],
        'Continuation owner must be the current, distinct native run')
    root = Path(output_dir); root.mkdir(exist_ok=False); began = time.monotonic_ns(); files = []
    record = {'schema': RECORD_SCHEMA, 'status': 'running', 'stage': 'donor_binding', 'controls': spec,
        'retained_copy_lineage': deepcopy(lineage), 'files': files,
        'original_native_owner': {'run_id': built['original_native_run_id'],
            'project_path': lineage['original_project_path'],
            'label': 'original analysis owner; primary retained extraction stays Analyze-free'},
        'continuation_native_owner': {'run_id': run_id, 'project_path': str(project),
            'label': 'auxiliary continuation owner; one contained batch Analyze in the owned copy'},
        'auxiliary_analyze_calls': 0, 'auxiliary_analyze_calls_attempted': 0, 'primary_fresh_solve_performed': False,
        'production_timing_eligible': False, 'primary_reference_or_timing_result': False,
        'scientifically_qualified': False, 'convergence_qualified': False, 'timing': {},
        'time_limits': {'auxiliary_batch_timeout_seconds': spec['batch_resources']['timeout_seconds'],
            'meaning': 'operational safeguard on the contained batch process; never a convergence criterion'}}
    original_definition = None
    try:
        original_definition = Path(lineage['original_project_path']).read_bytes()
        def bound(name):
            return data_protocol.loads(backend.retained_bound_member(bound_runtime, antenna_recovery.PREFIX + name)[1])
        record['donor_binding'] = donor_binding(spec, bound('original.yaml'), bound('report.yaml'))
        record['stage'] = 'original_readback'
        physical = antenna_trace_rank.physical_snapshot(hfss, project, 'HFSSDesign1')
        state = antenna_resident.solution_state(hfss, setup.name)
        require(state['mesh'] and all(state['fields'].values()) and all(state['matrix_data'].values()),
            'Retained original mesh, fields or matrix data missing')
        record['original_solution_state'] = state
        rosters = {name: list(hfss.osolution.ListVariations(setup.name + ' : ' + name)) for name in ('LastAdaptive', 'DesignSweep')}
        require(all(rosters.values()), 'Retained original solution roster absent')
        record['original_solution_rosters'] = rosters
        history_path = root / 'retained-original-history.prof'
        prior = antenna_trace_rank.source_profile(hfss, history_path).decode('latin-1'); files.append(str(history_path))
        history = profile_history(prior, record['donor_binding']['original_batch_resources'])
        require(bool(history['adaptive_pass_numbers']) and history['adaptive_pass_numbers'][-1] == spec['expected_donor_last_pass']
            and history['final_tetrahedra'] == spec['expected_donor_tetrahedra']
            and history['final_matrix_size'] == spec['expected_donor_unknowns'],
            'Copied original profile last pass differs from the expected donor facts')
        record['original_profile_history'] = history
        baseline_convergence = convergence_passes(hfss, root / 'retained-original-convergence.conv')
        files.append(baseline_convergence['path'])
        require(baseline_convergence['last_pass'] == spec['expected_donor_last_pass'],
            'Copied original convergence last pass differs from the expected donor facts')
        record['original_convergence'] = baseline_convergence
        power = antenna_power.verify(hfss, simir, built, project, phase='continuation_original_readback')
        record['original_power_readback'] = power
        record['original_port_readback'] = antenna_ports.verify(hfss, simir, built['node_object_map'], project,
            phase='continuation_original_readback')
        record['baseline'] = baseline_result(retained_result, built, root, request, power['source'])
        files.extend(record['baseline']['files'])
        record['stage'] = 'original_mesh_export'
        original_mesh = algebraic.export_complete_mesh(hfss, root / 'original-mesh', backend)
        files.extend(original_mesh['native_files']); record['original_mesh'] = original_mesh
        record['profile_versus_complete_mesh'] = {'profile_final_tetrahedra': history['final_tetrahedra'],
            'complete_mesh_elements': original_mesh['exported_element_count'],
            'convergence_last_solved_elements': baseline_convergence['last_solved_elements'],
            'note': 'Recorded native counts; identity below is byte-exact, counts are not the proof'}
        original_setup = algebraic.saved_setup(project)
        record['stage'] = 'minimum_passes_change'; started = time.monotonic_ns()
        setup.auto_update = False
        setup.props['MinimumPasses'] = spec['minimum_passes']
        try:
            require(setup.update() is True, 'Native minimum-passes update failed')
        finally:
            setup.auto_update = True
        require(hfss.save_project() is True, 'Setup change save failed')
        record['saved_setup'] = verify_setup(original_setup, algebraic.saved_setup(project), spec)
        record['timing']['setup_change_seconds'] = (time.monotonic_ns() - started) / 1e9
        require(antenna_resident.solution_state(hfss, setup.name) == state,
            'Minimum-passes change altered the retained native solution state')
        require(antenna_trace_rank.physical_snapshot(hfss, project, 'HFSSDesign1') == physical,
            'Setup change altered the physical model')
        record['stage'] = 'reopen_before_analyze'; started = time.monotonic_ns()
        hfss = reopen_owned_copy(hfss, desktop, hfss_factory, project, ownership)
        setup = hfss.get_setup('study_design')
        require(setup is not None and setup.name == 'study_design', 'Reopened copy lacks the retained setup')
        record['timing']['reopen_seconds'] = (time.monotonic_ns() - started) / 1e9
        require(antenna_resident.solution_state(hfss, setup.name) == state,
            'Saved/reopened copy lost the retained mesh or fields before Analyze')
        require(antenna_trace_rank.physical_snapshot(hfss, project, 'HFSSDesign1') == physical,
            'Reopened copy physical model differs')
        record['saved_setup_after_reopen'] = verify_setup(original_setup, algebraic.saved_setup(project), spec)
        before = algebraic.export_complete_mesh(hfss, root / 'mesh-before-analyze', backend)
        files.extend(before['native_files']); record['mesh_before_analyze'] = before
        record['pre_analyze_mesh_identity'] = algebraic.complete_mesh_identity(original_mesh['path'], before['path'])
        record['power_readback_before_analyze'] = antenna_power.verify(hfss, simir, built, project,
            phase='continuation_before_analyze')
        record['port_readback_before_analyze'] = antenna_ports.verify(hfss, simir, built['node_object_map'], project,
            phase='continuation_before_analyze')
        require(record['power_readback_before_analyze']['source'] == power['source'], 'Source readback changed before Analyze')
        record['stage'] = 'contained_batch_analyze'
        errors = backend.solver_error_message_snapshot(hfss)
        require(record['auxiliary_analyze_calls_attempted'] < spec['maximum_fresh_analyze_calls'],
            'One-control fresh Analyze allowance exhausted')
        record['auxiliary_analyze_calls_attempted'] += 1
        invocation = {'schema': batch.INVOCATION_SCHEMA, 'resources': spec['batch_resources'],
            'retained_solution_continuation': True, 'prior_profile_text': prior}
        hfss, setup, solve = batch.run(hfss, desktop, setup, simir, project, root, bound_runtime=bound_runtime,
            backend=backend, ownership=ownership, protected=protected, hfss_factory=hfss_factory, invocation=invocation)
        record['auxiliary_analyze_calls'] += 1
        record['batch_solve'] = solve; files.extend(solve.get('files', []))
        record['stage'] = 'post_analyze_readback'
        after_state = antenna_resident.solution_state(hfss, setup.name)
        require(after_state['mesh'] and all(after_state['fields'].values()) and all(after_state['matrix_data'].values()),
            'Continuation did not leave native mesh, fields and matrix data')
        record['solution_state_after_analyze'] = after_state
        require(antenna_trace_rank.physical_snapshot(hfss, project, 'HFSSDesign1') == physical,
            'Continuation changed the physical model')
        record['saved_setup_after_analyze'] = verify_setup(original_setup, algebraic.saved_setup(project), spec)
        current = Path(solve['invocation_profile']['current_invocation_path']).read_text(encoding='latin-1')
        record['current_invocation'] = invocation_evidence(current, spec, history)
        after_convergence = convergence_passes(hfss, root / 'continuation-convergence.conv')
        files.append(after_convergence['path']); record['continuation_convergence'] = after_convergence
        record['pass_lineage'] = pass_lineage(baseline_convergence, after_convergence, spec)
        after_mesh = algebraic.export_complete_mesh(hfss, root / 'mesh-after-analyze', backend)
        files.extend(after_mesh['native_files']); record['mesh_after_analyze'] = after_mesh
        record['mesh_refinement'] = mesh_refinement(original_mesh, after_mesh)
        record['stage'] = 'continuation_export'; started = time.monotonic_ns()
        folder = root / 'continuation'; folder.mkdir(exist_ok=False)
        power_after = antenna_power.verify(hfss, simir, built, project, phase='continuation_after_analyze')
        require(power_after['source'] == power['source'], 'Source readback changed by the continuation')
        record['power_readback_after_analyze'] = power_after
        record['port_readback_after_analyze'] = antenna_ports.verify(hfss, simir, built['node_object_map'], project,
            phase='continuation_after_analyze')
        rf_path = folder / 'antenna-complex-rf.yaml'
        rf = antenna_rf.export(hfss, simir, setup.name, source_binding, rf_path, backend,
            power_context={'built': built, 'source': power_after['source'], 'project_path': project})
        algebraic.required_result(rf, request, power_after['source'])
        base = record['baseline']
        record['continuation_result'] = {'rf_result_path': str(rf_path), 's11': rf['s11'],
            'impedance_ohm': rf['impedance_ohm'], 'power': rf['power'], 'power_closure': _closure(rf['power']),
            'difference_from_baseline': {
                'complex_s11_absolute': abs(complex(*rf['s11'][0]) - complex(*base['s11'][0])),
                'complex_impedance_ohm_absolute': abs(complex(*rf['impedance_ohm'][0]) - complex(*base['impedance_ohm'][0])),
                'power_absolute_w': {key: abs(rf['power'][key][0] - base['power'][key][0])
                    for key in ('radiated_power_w', 'copper_loss_w', 'dielectric_loss_w', 'accepted_power_w')},
                'interpretation': 'Continued-pass sensitivity beside the retained baseline; not an error bound, convergence or reference qualification'},
            'scientifically_qualified': False, 'production_output': False}
        files.extend([str(rf_path), rf['native_observation_path']]); files.extend(rf['power'].get('native_files', []))
        files.extend(item['raw_path'] for item in rf['power']['native_integrals'])
        definition = antenna_resident.capture_project_definition(hfss, project, folder / 'project-definition.aedt')
        record['continuation_project_definition'] = definition; files.append(definition['artifact']['path'])
        require(backend.solver_message_delta(errors, backend.solver_error_message_snapshot(hfss)) == [],
            'Fresh native solver errors in continuation')
        record['timing']['extraction_seconds'] = (time.monotonic_ns() - started) / 1e9
        record['timing'].update(batch_native_elapsed_seconds=solve.get('native_elapsed_seconds'),
            native_solution_process_seconds=solve.get('native_solution_process_seconds'),
            batch_helper_elapsed_seconds=solve.get('elapsed_seconds'))
        record['reuse_observed'] = {'mesh': True, 'fields_before_analyze': True, 'matrix_data_flag_before_analyze': True,
            'factorization': None, 'saved_answer': False, 'basis': 'native BasisOrder unchanged in the saved setup',
            'evidence': 'exact pre-Analyze mesh identity, native HasMesh/HasFields/HasMatrixData readback and the separated current-invocation profile'}
        record['status'] = 'completed'; record['stage'] = 'completed'
    except BaseException as exc:
        record.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc),
            'stage': record['stage'], 'traceback': traceback.format_exc(limit=24)})
    finally:
        try:
            record['original_project_definition_unchanged'] = (original_definition is not None
                and Path(lineage['original_project_path']).read_bytes() == original_definition)
            require(record['original_project_definition_unchanged'], 'Original external project definition changed')
        except BaseException as exc:
            record['status'] = 'failed'; record['preservation_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        # Preserve partial native exports even when validation raised. The
        # directory is create-only owned; nothing outside it is touched.
        try:
            for candidate in root.rglob('*'):
                if candidate.is_file():
                    require(not candidate.is_symlink() and candidate.resolve().is_relative_to(root.resolve()),
                        'Continuation output escaped the owned directory')
                    if str(candidate) not in files:
                        files.append(str(candidate))
        except BaseException as exc:
            record['status'] = 'failed'; record['output_inventory_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        record['timing']['elapsed_seconds'] = (time.monotonic_ns() - began) / 1e9
        record['timing_meaning'] = ('Auxiliary numerical validation of a continued adaptive pass at the control\'s own cores; '
            'not a first-solution benchmark, ranked speed claim or production passed reference')
        record['cleanup_ownership'] = {'desktop_shutdown': 'Caller canonical API owns explicit close/release and process receipt',
            'original_project_modified': False if record.get('original_project_definition_unchanged') else None,
            'owned_copy_contains_continued_passes': True, 'helper_closed_desktop': False,
            'batch_cleanup': 'owned batch helper records its own containment and post-batch invariants on every path'}
        path = root / 'adaptive-continuation.yaml'; backend.write_json_create_once(path, record); files.append(str(path))
    return hfss, record
