"""Owned saved-field export orchestration; every RF numerical operation is Rust."""
from pathlib import Path
import json
import os
import subprocess
from . import coax_coupling as coax, coax_field_loss as native, coax_field_loss_recovery as recovery


def require(ok, message):
    if not ok:
        raise ValueError('HFSS coherent loss orchestration: '+message)


class PostprocessOnly:
    """The coherent exporter cannot reach native construction/mesh/Analyze APIs."""
    def __init__(self, value, *, kind='app', attempted=None):
        self._value = value
        self._kind = kind
        self.attempted = [] if attempted is None else attempted
    def __getattr__(self, name):
        allowed = {
            'app': {'edit_sources', 'osolution', 'odesign'},
            'solution': {'GetAllSources', 'GetAllSourceModes', 'GetAllSourceMagnitudes',
                'GetAllSourcePhases', 'GetExcitationScaling', 'GetIncludePortPostProcessing',
                'GetValidISolutionList', 'HasFields', 'GetSolveRangeInfo'},
            'design': {'GetNominalVariation', 'GetModule'},
            'FieldsReporter': {'CalcStack', 'EnterQty', 'CalcOp', 'EnterSurf', 'ExportToFile', 'CalculatorWrite'},
        }
        if name not in allowed.get(self._kind, set()):
            self.attempted.append({'kind': self._kind, 'operation': name})
            raise ValueError('Zero-Analyze postprocessing forbids '+self._kind+'.'+name)
        if self._kind == 'app' and name in {'osolution', 'odesign'}:
            return PostprocessOnly(getattr(self._value, name), kind={
                'osolution': 'solution', 'odesign': 'design'}[name], attempted=self.attempted)
        if self._kind == 'design' and name == 'GetModule':
            def get_module(module):
                if module != 'FieldsReporter':
                    self.attempted.append({'kind': 'design', 'operation': 'GetModule('+str(module)+')'})
                    raise ValueError('Zero-Analyze postprocessing forbids native module '+str(module))
                return PostprocessOnly(self._value.GetModule(module), kind=module, attempted=self.attempted)
            return get_module
        return getattr(self._value, name)


def saved_storage(project_path, frequency_hz, *, quantities, expected_frequencies_hz=None):
    """Read actual copied native headers; no precision/unit inference from names."""
    if expected_frequencies_hz is not None:
        from .coax_saved_fields import observe_database, C26_IDENTITY
        database = observe_database(project_path, expected_frequencies_hz, quantities=quantities, identity=C26_IDENTITY)
        matched = [v for v in database['fields'] if quantities.quantities_equal(str(frequency_hz)+'Hz',
            str(v['frequency_hz'])+'Hz', dimension='frequency', allow_unit_conversion=True)]
        require(len(matched) == 1, 'Unique database-bound saved field required')
        return {'verified': True, 'frequency_hz': frequency_hz, 'database': database,
            'verification_scope': 'Exact bound eight-frequency native field map/header/source-vector identities',
            'headers': matched, 'precision_context': 'IEEE-binary32-complex-components',
            'precision_interpretation_verified': False, 'physical_qualified': False}
    from metaclaw_core.aedt_edit.document import AedtDocument
    from .coax_curvature import _scalars
    project = Path(project_path)
    root = project.parent/(project.stem+'.aedtresults')
    matches = []
    for path in sorted(root.rglob('fields.evtrs')):
        require(0 < path.stat().st_size <= 16384, 'Bounded native stored-field header required')
        # Reuse the strict scoped block parser with an in-memory envelope.
        # This is not a native project or a saved-project evidence replacement.
        raw = path.read_bytes()
        require(raw.strip().startswith(b"$begin 'Header'") and raw.strip().endswith(b"$end 'Header'"),
                'Exact native Header block required')
        document = AedtDocument(b"$begin 'AnsoftProject'\n"+raw+b"\n$end 'AnsoftProject'\n")
        header = _scalars(document, ('AnsoftProject', 'Header'))
        if not quantities.quantities_equal(str(frequency_hz)+'Hz', header.get('Frequency'),
            dimension='frequency', default_unit='Hz', allow_unit_conversion=True):
            continue
        require(quantities.integer_equal(2, header.get('NumSources'))
            and header.get('DataFormat') == 'BINARY' and header.get('DataPrecision') == 'Float'
            and header.get('BigEndian') == 'false'
            and [header.get('Source_1'), header.get('Source_2')] == ['Port_1__Mode_1', 'Port_2__Mode_1'],
            'Actual two-source Float complex field storage differs')
        vectors = [path.with_name('fields.evtrs_'+str(i)) for i in range(2)]
        require(all(p.is_file() and 0 < p.stat().st_size <= 64*1024*1024 for p in vectors),
                'Both actual saved native source vectors required')
        matches.append({'header': str(path), 'actual': header,
            'native_frequency_storage_context': 'Candidate Hz header lookup only; independent native unit authority must be verified by the saved-frequency readback',
            'native_frequency_storage_context_verified': False,
            'source_vectors': [{'path': str(p), 'bytes': p.stat().st_size} for p in vectors]})
    require(matches, 'Actual matching saved-field headers absent')
    return {'verified': True, 'frequency_hz': frequency_hz, 'headers': matches,
        'verification_scope': 'Actual header scalar and source-vector existence/size checks only',
        'precision_context': 'IEEE-binary32-complex-components',
        'precision_interpretation_verified': False, 'physical_qualified': False}


def export_reference(hfss, simir, built, project_path, output_dir, *, bound_runtime, backend,
                     native_network_path, run_id):
    """Exactly eight patterns at each of the eight frozen saved frequencies."""
    request = recovery.request(simir)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    helper, _ = backend.retained_bound_member(bound_runtime, recovery.PREFIX+'rust/coax-field-loss-reference.exe')
    require(Path(helper).name == 'coax-field-loss-reference.exe', 'Exact bound Rust helper required')
    c = simir['metadata']['coax_coupling']
    geometry = {'inner_radius_m': c['inner_radius_mm']*1e-3,
        'outer_bore_radius_m': c['outer_bore_radius_mm']*1e-3,
        'outer_radius_m': c['outer_radius_mm']*1e-3, 'length_m': c['length_mm']*1e-3,
        'conductivity_s_m': c['conductivity_s_m'], 'dielectric_relative_permittivity': c['relative_permittivity'],
        'reference_ohms': c['reference_ohms']}
    operations = []
    def rust(label, operation):
        source = root/(label+'-request.json')
        output = root/(label+'-result.json')
        require(not source.exists() and not output.exists(), 'Create-only Rust operation files required')
        source.write_text(json.dumps({'schema': 'metaclaw.coax-field-loss-reference-request/1',
            'operation': operation}, indent=2, allow_nan=False)+'\n')
        with (root/(label+'-stdout.log')).open('xb') as stdout, (root/(label+'-stderr.log')).open('xb') as stderr:
            result = subprocess.run([str(helper), str(source), str(output)], check=False,
                stdout=stdout, stderr=stderr, timeout=30,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        operations.append({'operation': operation['action'], 'request': str(source),
            'output': str(output), 'exit_code': result.returncode})
        (root/'operation-ledger.json').write_text(json.dumps(operations, indent=2)+'\n')
        require(result.returncode == 0 and output.is_file(), 'Rust reference operation refused; raw evidence retained')
        value = json.loads(output.read_text())
        require(value.get('schema') == 'metaclaw.coax-field-loss-reference-operation/1'
            and value.get('physical_qualified') is False and value.get('native_authority_verified') is False,
            'Rust reference operation must not claim native/physical authority')
        return value
    roster = rust('port-planes', {'action': 'roster', 'geometry': geometry})
    initial = rust('initial-sources', {'action': 'initial_sources'})['result']['drives']
    binding = {'geometry_id': str(Path(project_path).resolve()), 'extraction_id': run_id,
        'circuit_id': 'unchanged-IHP-coax-candidate', 'port_names': ['P1', 'P2'],
        'reference_planes': ['actual-annular-face:z=0m', 'actual-annular-face:z=0.001m'],
        'reference_ohms': [50., 50.], 'wave_convention': 'power-rms:+jwt'}
    network = rust('raw-network', {'action': 'raw_network', 'touchstone_path': str(native_network_path),
        'binding': binding, 'provenance': {'source_kind': 'native_output', 'native_run_id': run_id,
            'geometry_artifact': str(Path(project_path).resolve()), 'network_artifact': str(native_network_path),
            'material_ids': [m['id'] for m in simir['materials']],
            'limitations': ['Raw unqualified coherent-source calibration only; original network passivity failure retained.']}})['result']
    proxy = PostprocessOnly(hfss)
    rows = []
    source_restored = None
    try:
        for index, frequency in enumerate(c['observation_frequencies_hz']):
            prefix = 'f'+str(index)
            storage = saved_storage(project_path, frequency, quantities=backend.native_quantities,
                expected_frequencies_hz=c['observation_frequencies_hz'])
            (root/(prefix+'-actual-field-storage.json')).write_text(json.dumps(storage, indent=2)+'\n')
            matching = [s for s in network['samples'] if backend.native_quantities.quantities_equal(
                str(frequency)+'Hz', str(s['frequency_hz'])+'Hz', dimension='frequency', allow_unit_conversion=True)]
            require(len(matching) == 1, 'Exact raw native scattering sample required at every field frequency')
            scattering = matching[0]['scattering']
            measured = {}
            def measure(source):
                name = prefix+'-'+source['role']
                raw = native.export_pattern(proxy, built['port_excitations'], built['node_object_map'],
                    source, coax.field_solution(simir, 'coax_full_network'), frequency, roster, root/name,
                    quantities=backend.native_quantities, database_project_path=project_path,
                    expected_frequencies_hz=c['observation_frequencies_hz'])
                total = rust(name+'-loss', {'action': 'loss_total',
                    'surface_loss_raw': [v['raw_scalar'] for v in raw['conductor_losses']],
                    'unit_context': 'native-SurfaceLossDensity-surface-integral-average-SI-W'})['result']
                calibration = rust(name+'-calibration', {'action': 'calibrate_native', 'geometry': geometry,
                    'source': source, 'frequency_hz': frequency, 'field_convention': 'HFSS-FieldsCalculator-peak:+jwt',
                    'scattering': scattering, 'channels': raw['channels']})['result']
                measured[source['role']] = {'raw': raw, 'loss': total, 'calibration': calibration}
            for source in initial:
                measure(source)
            floor = rust(prefix+'-resolution', {'action': 'resolution_floor',
                'one_port_loss_w': [measured[name]['loss']['total_loss_w'] for name in ['P1_only', 'P2_only']],
                'saved_field_precision': storage['precision_context']})['result']['minimum_resolved_direct_loss_w']
            design = rust(prefix+'-balanced-plan', {'action': 'plan',
                'common_w': measured['common']['loss']['total_loss_w'],
                'differential_w': measured['differential']['loss']['total_loss_w'],
                'minimum_resolved_direct_loss_w': floor})['result']
            for source in design['drives'][2:]:
                measure(source)
            require(len(measured) == 8, 'Complete eight-pattern source roster required')
            common = measured['common']['calibration']['voltage_rms_fine_v']
            differential = measured['differential']['calibration']['voltage_rms_fine_v']
            thermal = rust(prefix+'-thermal', {'action': 'reduce', 'measurements': {
                key+'_w': measured[role]['loss']['total_loss_w'] for key, role in [
                    ('common', 'common'), ('differential', 'differential'), ('real_plus', 'real_plus'),
                    ('real_minus', 'real_minus'), ('imaginary_plus', 'imaginary_plus'), ('imaginary_minus', 'imaginary_minus')]},
                'voltage_basis_rms_v_per_sqrt_w': [common[0], differential[0], common[1], differential[1]],
                'controls': {'reference_ohms': [50., 50.], 'temperature_k': 300.,
                    'minimum_resolved_direct_loss_w': floor, 'maximum_voltage_basis_condition': 1e8,
                    'maximum_relative_solve_residual': 1e-10}})['result']
            row = {'frequency_hz': frequency, 'measurements': measured, 'thermal_reference': thermal,
                'all_source_calibrations_accepted': all(v['calibration']['numerical_calibration_accepted'] for v in measured.values()),
                'physical_qualified': False}
            (root/(prefix+'-complete.json')).write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')
            rows.append(row)
    finally:
        # Any failed readback/calibration still restores the original source.
        source_restored = native.apply_and_observe_source(proxy, built['port_excitations'], initial[0],
            quantities=backend.native_quantities, raw_events_path=root/'restored-source-raw.jsonl')
        (root/'restored-source.json').write_text(json.dumps(source_restored, indent=2, allow_nan=False)+'\n')
        (root/'forbidden-operation-attempts.json').write_text(json.dumps(proxy.attempted, indent=2)+'\n')
    return {'schema': 'metaclaw.coax-native-field-loss-reference/1', 'rows': rows,
        'all_eight_frequencies_complete': len(rows) == 8, 'source_restored_before_save': source_restored,
        'original_native_run_id': request['original_native_run_id'], 'export_owner_run_id': run_id,
        'native_analysis_performed': False, 'forbidden_operation_attempts': proxy.attempted,
        'original_network_passivity_failure_retained': True, 'physical_qualified': False,
        'native_files': [str(p) for p in root.rglob('*') if p.is_file()]}
