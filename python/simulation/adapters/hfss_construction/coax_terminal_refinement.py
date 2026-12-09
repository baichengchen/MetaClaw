"""Raw terminal fields only; closed03 loss/Q is immutable, Rust owns numerics."""
from pathlib import Path
import json
import os
import subprocess
from . import coax_coupling as coax, coax_field_loss as native
from . import coax_field_loss_run as loss_run, coax_field_loss_recovery as loss_recovery
from . import coax_terminal_recovery as recovery

COUNTS = [64, 128, 256, 512]
ROLES = ['P1_only', 'P2_only', 'common', 'differential']


def require(ok, message):
    if not ok:
        raise ValueError('HFSS terminal-integral export: '+message)


class TerminalPostprocessOnly(loss_run.PostprocessOnly):
    """No construction/solve surface, and no new conductor-loss measurements."""
    def __getattr__(self, name):
        if self._kind == 'FieldsReporter' and name in {'EnterSurf', 'CalculatorWrite'}:
            self.attempted.append({'kind': self._kind, 'operation': name})
            raise ValueError('Terminal refinement reuses fixed closed03 loss/Q; '+name+' is forbidden')
        value = super().__getattr__(name)
        if isinstance(value, loss_run.PostprocessOnly):
            return TerminalPostprocessOnly(value._value, kind=value._kind, attempted=self.attempted)
        if self._kind == 'design' and name == 'GetModule':
            def module(kind):
                result = value(kind)
                return TerminalPostprocessOnly(result._value, kind=result._kind, attempted=self.attempted)
            return module
        return value


def export_pattern(hfss, records, drive, solution, frequency_hz, root, points,
                   *, expected_frequencies_hz, project_path, quantities):
    root.mkdir(exist_ok=False)
    availability = native.observe_saved_frequency(hfss, solution, frequency_hz, quantities=quantities,
        raw_events_path=root/'raw-saved-frequency-getter-events.jsonl',
        database_project_path=project_path, expected_frequencies_hz=expected_frequencies_hz)
    source = native.apply_and_observe_source(hfss, records, drive, quantities=quantities,
        raw_events_path=root/'raw-source-getter-events.jsonl')
    (root/'source-readback.json').write_text(json.dumps(source, indent=2, allow_nan=False)+'\n')
    (root/'field-availability.json').write_text(json.dumps(availability, indent=2, allow_nan=False)+'\n')
    intrinsics = ['Freq:=', format(frequency_hz, '.17g')+'Hz', 'Phase:=', '0deg']
    channels = native.export_vector_channels(hfss.odesign.GetModule('FieldsReporter'), root,
        points, solution, intrinsics)
    raw = {'schema': 'metaclaw.coax-native-terminal-pattern/1', 'source': source,
        'field_availability': availability, 'frequency_hz': frequency_hz,
        'point_file': str(points), 'counts': COUNTS, 'point_count': 3840,
        'channels': channels, 'new_loss_measurement_performed': False, 'physical_qualified': False}
    (root/'raw-pattern.json').write_text(json.dumps(raw, indent=2, allow_nan=False)+'\n')
    return raw


def export_reference(hfss, simir, built, project_path, output_dir, *, bound_runtime, backend, run_id):
    recovery.request(simir)
    proof = built['coax_retained_source_proof']
    closed = recovery.bound_reference(simir, bound_runtime, backend, proof)
    binding = built['terminal_integral_refinement_reference']
    require(binding.get('verified') is True and binding.get('fixed_closed_Q_unchanged') is True
        and binding.get('new_six_power_gate_accepted')is True,
        'Exact replayed closed03 loss/Q binding required')
    recovery.validate_requalification(binding.get('closed_loss_requalification'))
    helper, _ = backend.retained_bound_member(bound_runtime,
        loss_recovery.PREFIX+'rust/coax-field-loss-reference.exe')
    recovery.helper_capabilities(helper)
    root = Path(output_dir); root.mkdir(exist_ok=False)
    c = simir['metadata']['coax_coupling']
    geometry = {'inner_radius_m': c['inner_radius_mm']*.001,
        'outer_bore_radius_m': c['outer_bore_radius_mm']*.001,
        'outer_radius_m': c['outer_radius_mm']*.001, 'length_m': c['length_mm']*.001,
        'conductivity_s_m': c['conductivity_s_m'],
        'dielectric_relative_permittivity': c['relative_permittivity'], 'reference_ohms': c['reference_ohms']}
    ledger = []
    def rust(name, operation):
        source = root/(name+'-request.json'); output = root/(name+'-result.json')
        source.write_text(json.dumps({'schema': 'metaclaw.coax-field-loss-reference-request/1',
            'operation': operation}, indent=2, allow_nan=False)+'\n')
        result = subprocess.run([str(helper), str(source), str(output)], capture_output=True, text=True,
            timeout=60, check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        (root/(name+'-stdout.log')).write_text(result.stdout)
        (root/(name+'-stderr.log')).write_text(result.stderr)
        ledger.append({'name': name, 'action': operation['action'], 'exit_code': result.returncode})
        (root/'operation-ledger.json').write_text(json.dumps(ledger, indent=2)+'\n')
        require(result.returncode == 0 and output.is_file(), 'Rust terminal operation refused: '+name)
        value = json.loads(output.read_text())
        require(value.get('schema') == 'metaclaw.coax-field-loss-reference-operation/1'
            and value.get('physical_qualified') is False and value.get('native_authority_verified') is False,
            'Exact bounded single-solver operation receipt required')
        return value['result']
    requalification=recovery.validate_requalification(rust('closed03-requalification',
        {'action': 'requalify_closed_reference', 'reference': closed}))
    roster = rust('terminal-roster', {'action': 'roster_counts', 'geometry': geometry, 'counts': COUNTS})
    require(set(roster) == {'points_m', 'groups'} and len(roster['points_m']) == 3840
        and len(roster['groups']) == 16 and all(len(p) == 3 and all(backend.native_quantities.finite_numeric(v)
            for v in p) for p in roster['points_m']), 'Complete Rust four-level physical-plane roster required')
    points = root/'terminal-port-plane-points.pts'
    points.write_text('Unit=meter\n'+'\n'.join(' '.join(format(v, '.17g') for v in p)
        for p in roster['points_m'])+'\n', encoding='ascii')
    drives = rust('initial-sources', {'action': 'initial_sources'})['drives']
    require([v['role'] for v in drives] == ROLES, 'Exact four-source planner roster required')
    scattering = rust('closed03-source-basis', {'action': 'raw_network',
        'touchstone_path': str(backend.retained_bound_member(bound_runtime, recovery.PREFIX+'closed03-network.s2p')[0]),
        'binding': built['terminal_integral_refinement_source_basis']['binding'],
        'provenance': built['terminal_integral_refinement_source_basis']['provenance']})['samples']
    proxy = TerminalPostprocessOnly(hfss)
    rows = []; restored = None
    try:
        for index, frequency in enumerate(c['observation_frequencies_hz']):
            storage = loss_run.saved_storage(project_path, frequency, quantities=backend.native_quantities,
                expected_frequencies_hz=c['observation_frequencies_hz'])
            (root/('f'+str(index)+'-actual-field-storage.json')).write_text(json.dumps(storage, indent=2)+'\n')
            old = closed['rows'][index]
            require(backend.native_quantities.quantities_equal(str(frequency)+'Hz', str(old['frequency_hz'])+'Hz',
                dimension='frequency', allow_unit_conversion=True), 'Complete exact closed03 frequency roster required')
            matched = [s for s in scattering if backend.native_quantities.quantities_equal(str(frequency)+'Hz',
                str(s['frequency_hz'])+'Hz', dimension='frequency', allow_unit_conversion=True)]
            require(len(matched) == 1, 'Exact raw source scattering basis required')
            patterns = {}
            for drive in drives:
                name = 'f'+str(index)+'-'+drive['role']
                raw = export_pattern(proxy, built['port_excitations'], drive,
                    coax.field_solution(simir, 'coax_full_network'), frequency, root/name, points,
                    expected_frequencies_hz=c['observation_frequencies_hz'], project_path=project_path,
                    quantities=backend.native_quantities)
                series = rust(name+'-integrals', {'action': 'integrate_native_counts', 'geometry': geometry,
                    'counts': COUNTS, 'source': drive, 'frequency_hz': frequency,
                    'field_convention': 'HFSS-FieldsCalculator-peak:+jwt', 'scattering': matched[0]['scattering'],
                    'channels': raw['channels']})
                patterns[drive['role']] = {'raw': raw, 'integrals': series}
            row = {'frequency_hz': frequency, 'patterns': patterns,
                'source_scattering': matched[0]['scattering'],
                'closed03_loss_Q_unchanged': True, 'physical_qualified': False}
            (root/('f'+str(index)+'-complete.json')).write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')
            rows.append(row)
    finally:
        restored = native.apply_and_observe_source(proxy, built['port_excitations'], drives[0],
            quantities=backend.native_quantities, raw_events_path=root/'restored-source-raw.jsonl')
        (root/'restored-source.json').write_text(json.dumps(restored, indent=2, allow_nan=False)+'\n')
        (root/'forbidden-operation-attempts.json').write_text(json.dumps(proxy.attempted, indent=2)+'\n')
    return {'schema': 'metaclaw.coax-native-terminal-integral-refinement/1', 'rows': rows,
        'counts': COUNTS, 'source_roles': ROLES, 'all_eight_frequencies_complete': len(rows) == 8,
        'source_restored_before_save': restored, 'original_native_run_id': closed['original_native_run_id'],
        'closed_loss_export_run_id': closed['export_owner_run_id'], 'export_owner_run_id': run_id,
        'closed03_source_basis': {
            'network_path': str(backend.retained_bound_member(bound_runtime, recovery.PREFIX+'closed03-network.s2p')[0]),
            'binding': built['terminal_integral_refinement_source_basis']['binding'],
            'provenance': built['terminal_integral_refinement_source_basis']['provenance']},
        'fixed_closed_Q_unchanged': True, 'closed_loss_requalification':requalification,
        'new_six_power_gate_accepted':True,'new_loss_measurement_performed': False,
        'native_analysis_performed': False, 'forbidden_operation_attempts': proxy.attempted,
        'physical_qualified': False, 'native_files': [str(p) for p in root.rglob('*') if p.is_file()]}
