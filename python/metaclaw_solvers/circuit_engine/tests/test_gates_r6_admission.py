"""R6 sampled-admission and native compatibility/SOA controls, not RF qualification."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import pytest

from metaclaw_solvers.circuit_engine import gates_r6 as gates
from metaclaw_solvers.circuit_engine import rfic_fixture_r6 as fixture
from metaclaw_solvers.circuit_engine.contracts import ACAnalysis, CircuitRunSpec, OPAnalysis
from metaclaw_solvers.circuit_engine.netlist import serialize
from metaclaw_solvers.circuit_engine.ngspice import NgspiceAdapter
from metaclaw_solvers.circuit_engine.rf_admission import Bias, fixture as device_fixture
from metaclaw_solvers.circuit_engine.xyce import XyceAdapter


@pytest.fixture
def scope():
    pdk = json.loads((gates.REPO/'docs/harp/PDK_ADMISSION.json').read_text(encoding='utf-8'))
    return pdk, fixture.frozen_target()


@pytest.fixture
def owned_root():
    root = gates.REPO/'tmp/harp/handover/raw/r6-prep/soa-bind-tests'
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='admission-', dir=root) as directory:
        yield Path(directory)


def test_coordinator_admission_covers_frozen_target_without_rewriting_metadata(scope):
    pdk, target = scope
    original = deepcopy(target)
    row = gates.admitted_device(pdk, target)
    assert row['rf_admitted'] is True
    assert row['frequencies_hz'] == [40e9, 58e9, 60e9, 62e9]
    assert len(row['vbe_v']) == 16
    binding = gates.compatibility_binding(row, target)
    assert binding['design_entry_sw_nqs'] == 0
    assert binding['ngspice_sw_nqs'] == 1
    assert binding['amendment'] == 'R6-A1'
    assert target == original


@pytest.mark.parametrize('frequency', [40e9, 58e9, 60e9, 62e9])
@pytest.mark.parametrize('vbe', [.65, .70, .75, .78, .80, .82, .84, .85, .86, .87, .88, .89, .90, .91, .92, .94])
def test_all_exact_admitted_samples_remain_eligible(scope, frequency, vbe):
    pdk, target = scope
    target['frequencies_hz'] = [frequency]
    target['bias']['vbe_v'] = target['device']['bias']['vbe_v'] = vbe
    assert gates.admitted_device(pdk, target)['rf_admitted'] is True


@pytest.mark.parametrize('mutation,reason', [
    ('frequency', 'RF_SCOPE_FREQUENCY'), ('between_spots', 'RF_SCOPE_FREQUENCY'),
    ('vbe', 'RF_SCOPE_VBE'), ('excluded_current', 'RF_SCOPE_VBE'), ('vce', 'RF_SCOPE_VCE'),
    ('nx', 'RF_SCOPE_NX'), ('ny', 'RF_SCOPE_NX'), ('temperature', 'RF_SCOPE_TEMPERATURE'),
    ('corner', 'RF_SCOPE_CORNER'), ('emitter', 'RF_SCOPE_REFERENCE_NODES'),
    ('substrate', 'RF_SCOPE_REFERENCE_NODES'), ('extra_bias', 'RF_SCOPE_BIAS_METADATA'),
    ('impedance', 'RF_SCOPE_IMPEDANCE'), ('harmonics', 'RF_SCOPE_ANALYSIS'),
    ('revision', 'RF_SCOPE_MODEL_SOURCE'), ('library', 'RF_SCOPE_MODEL_SOURCE'),
    ('library_bytes', 'RF_SCOPE_MODEL_SOURCE'), ('compatibility', 'RF_SCOPE_COMPATIBILITY'),
    ('delay', 'RF_SCOPE_COMPATIBILITY'), ('sw_nqs', 'RF_SCOPE_COMPATIBILITY'),
    ('evidence', 'RF_SCOPE_EVIDENCE'), ('unadmitted', 'RF_ADMITTED_ENTRY_REQUIRED'),
    ('truthy_admission', 'RF_ADMITTED_ENTRY_REQUIRED'), ('malformed', 'RF_ADMISSION_RECORD_INVALID')])
def test_out_of_scope_inputs_block_with_named_reasons(scope, mutation, reason):
    pdk, target = scope
    row = pdk['rf_admissions'][0]
    if mutation in ('frequency', 'between_spots'):
        target['frequencies_hz'] = [57e9 if mutation == 'frequency' else 59e9, 60e9, 62e9]
    elif mutation in ('vbe', 'excluded_current'):
        target['bias']['vbe_v'] = target['device']['bias']['vbe_v'] = .855 if mutation == 'vbe' else .96
    elif mutation == 'vce':
        target['bias']['vce_v'] = target['device']['bias']['vce_v'] = 1.3
    elif mutation == 'nx':
        target['bias']['Nx'] = target['device']['Nx'] = 5
    elif mutation == 'ny':
        target['device']['Ny'] = 2
    elif mutation == 'temperature':
        target['temperature_c'] = target['device']['temperature_c'] = 28.
    elif mutation == 'corner':
        target['corner'] = target['device']['corner'] = 'hbt_fast'
    elif mutation in ('emitter', 'substrate'):
        target['bias'][mutation+'_v'] = target['device']['bias'][mutation+'_v'] = .1
    elif mutation == 'extra_bias':
        target['bias']['undeclared'] = 1
    elif mutation == 'impedance':
        target['output_termination_ohm'] = 75.
    elif mutation == 'harmonics':
        target['harmonic_count'] = 1
    elif mutation == 'revision':
        target['device']['pdk_revision'] = 'changed-source'
    elif mutation == 'library':
        target['device']['model_library'] += '.other'
    elif mutation == 'library_bytes':
        target['device']['model_library_bytes'] += 1
    elif mutation == 'compatibility':
        row['compatibility']['overrides_both_dialects']['xrbi'] = 0.
    elif mutation == 'delay':
        row['compatibility']['matched_td_s'] *= 2
    elif mutation == 'sw_nqs':
        target['bias']['sw_nqs'] = target['device']['sw_nqs'] = 2
    elif mutation == 'evidence':
        row['evidence'] = ['tmp/harp/handover/absent-soa-bind-evidence.json']
    elif mutation in ('unadmitted', 'truthy_admission'):
        row['rf_admitted'] = False if mutation == 'unadmitted' else 'true'
    else:
        row.pop('vbe_v')
    with pytest.raises(gates.DependencyMissing, match=reason):
        gates.admitted_device(pdk, target)


@pytest.mark.parametrize('field', ['rf_admission_records', 'rf_admission_proposals', 'verified_devices'])
def test_legacy_inventory_and_proposals_cannot_admit_rf(scope, field):
    pdk, target = scope
    with pytest.raises(gates.DependencyMissing, match='RF_ADMITTED_ENTRY_REQUIRED'):
        gates.admitted_device({field: pdk['rf_admissions']}, target)


@pytest.mark.parametrize('records', [None, {}, 'true', [None], [True]])
def test_malformed_admission_records_are_named_blocks(scope, records):
    _, target = scope
    with pytest.raises(gates.DependencyMissing, match='RF_ADMISSION_RECORD_INVALID'):
        gates.admitted_device({'rf_admissions': records}, target)


def test_in_scope_admission_is_reported_while_upstream_gates_stay_blocked(scope, owned_root):
    pdk, target = scope
    suite = gates.R6Suite(owned_root, target, fixture.generate_layout(target), {'gates': {}})
    with pytest.raises(gates.DependencyMissing) as exc:
        suite.rf_device()
    assert 'R2_PASS_REQUIRED' in str(exc.value)
    assert 'G-XCHECK_ACCEPTED_ARTIFACT_REQUIRED' in str(exc.value)
    assert 'RF_DEVICE_ADMISSION_REQUIRED' not in str(exc.value)
    observed = suite.measurements['rf_device_admission']
    assert observed['found'] is observed['in_scope'] is True
    assert observed['run_compatibility_verified'] is False
    assert observed['compatibility_required']['ngspice_sw_nqs'] == 1


@pytest.mark.parametrize('empty', [False, True])
def test_admission_directory_evidence_retains_direct_raw_files(scope, owned_root, empty):
    pdk, target = scope
    directory = owned_root/'admission-evidence'
    directory.mkdir()
    files = set()
    if not empty:
        for name in ('summary.json', 'native/solver.log'):
            path = directory/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('synthetic evidence control\n', encoding='utf-8')
            files.add(path.resolve())
    pdk['rf_admissions'][0]['evidence'] = [str(directory)]
    suite = gates.R6Suite(owned_root, target, fixture.generate_layout(target), {})
    suite.pdk = pdk
    if empty:
        with pytest.raises(gates.DependencyMissing, match='RF_ADMISSION_RAW_EVIDENCE_REQUIRED'):
            suite.device_admission()
    else:
        suite.device_admission()
        assert suite.raw_paths == files
        assert suite.measurements['rf_device_admission']['evidence'] == [str(directory)]
        assert suite.measurements['rf_device_admission']['run_compatibility_verified'] is False


@pytest.fixture(scope='module')
def native_pair():
    root = gates.REPO/'tmp/harp/handover/raw/r6-prep/soa-bind-tests'
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='native-pair-', dir=root) as directory:
        work = Path(directory)
        pdk = json.loads((gates.REPO/'docs/harp/PDK_ADMISSION.json').read_text(encoding='utf-8'))
        target = fixture.frozen_target()
        admission = gates.admitted_device(pdk, target)
        runs_path = next(p for p in admission['evidence'] if Path(p).name == 'runs.json')
        runs = json.loads((gates.REPO/runs_path).read_text(encoding='utf-8'))
        receipts = []
        for dialect, engine in [('ngspice', 'ngspice-47'), ('xyce', 'Xyce')]:
            reference = next(r for r in runs if r['engine'] == dialect and r['state'] == 'accepted')
            library = next(Path(m['path']) for m in reference['provenance']['model_files'] if Path(m['path']).name == 'cornerHBT.lib')
            source = work/(dialect+'.cir')
            source.write_text(serialize(device_fixture(Bias(.85, sw_nqs=1), library)), encoding='ascii')
            adapter = (NgspiceAdapter(work/'ngspice', soa_monitor=True) if dialect == 'ngspice' else
                       XyceAdapter(work/'xyce', allow_npn13g2_soa_warnings=True))
            flags = dict(soa_monitor=True) if dialect == 'ngspice' else dict(
                allow_npn13g2_soa_warnings=True, soa_monitoring_lost=True)
            for analysis in (OPAnalysis(), ACAnalysis(58e9, 62e9, 3, 'lin')):
                spec = CircuitRunSpec(analysis, source, engine=dialect, model_manifest=(library,), corner='hbt_typ')
                result = adapter.run(spec)
                assert result.state == 'accepted', result.diagnostics
                analysis_binding = dict(kind='op') if isinstance(analysis, OPAnalysis) else dict(
                    kind='ac', frequencies_hz=target['frequencies_hz'])
                receipts.append(dict(engine=engine, state=result.state, temperature_c=27., corner='hbt_typ',
                    model_files=result.provenance['model_files'], raw=list(result.raw_artifacts.values()),
                    result=result.raw_artifacts['result.json'], compatibility=gates.compatibility_binding(admission, target),
                    pdk_revision=admission['pdk']['git_revision'], analysis=analysis_binding,
                    operating_point=dict(target['bias'], sw_nqs=1), **flags))
        suite = gates.R6Suite(work, target, fixture.generate_layout(target), {})
        yield suite, admission, {'native_receipts': receipts}


def test_actual_adapters_bind_reviewed_dialects_explicit_delay_and_soa_policy(native_pair):
    suite, admission, row = native_pair
    suite.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)
    assert suite.target['device']['sw_nqs'] == 0
    assert suite.target['bias']['sw_nqs'] == 0


@pytest.mark.parametrize('index,flag', [(0, 'soa_monitor'), (2, 'allow_npn13g2_soa_warnings'), (2, 'soa_monitoring_lost')])
@pytest.mark.parametrize('bad_value', [None, False, 'true', 1])
def test_baseline_rejects_missing_or_nonboolean_soa_flags_before_metrics(native_pair, monkeypatch, index, flag, bad_value):
    suite, admission, original = native_pair
    row = deepcopy(original)
    row['native_receipts'][index][flag] = bad_value
    monkeypatch.setattr(suite, 'receipt', lambda section: row)
    with pytest.raises(gates.DependencyMissing, match='R6_SOA_POLICY_REQUIRED'):
        suite.baseline()


@pytest.mark.parametrize('mutation', ['missing', 'sw_nqs', 'truthy_sw_nqs', 'exponent', 'delay', 'heating', 'truthy_heating', 'design_entry', 'revision'])
def test_native_compatibility_binding_cannot_be_omitted_or_changed(native_pair, mutation):
    suite, admission, original = native_pair
    row = deepcopy(original)
    receipt = row['native_receipts'][0]
    binding = receipt['compatibility']
    if mutation == 'missing':
        receipt.pop('compatibility')
    elif mutation == 'sw_nqs':
        binding['ngspice_sw_nqs'] = 0
    elif mutation == 'truthy_sw_nqs':
        binding['ngspice_sw_nqs'] = True
    elif mutation == 'exponent':
        binding['overrides_both_dialects']['xrbi'] = 0.
    elif mutation == 'delay':
        binding['matched_td_s'] *= 2
    elif mutation == 'heating':
        binding['self_heating'] = False
    elif mutation == 'truthy_heating':
        binding['self_heating'] = 1
    elif mutation == 'design_entry':
        binding['design_entry_sw_nqs'] = 1
    else:
        receipt['pdk_revision'] = 'different'
    with pytest.raises(gates.DependencyMissing, match='R6_COMPATIBILITY_BINDING_REQUIRED'):
        suite.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)


def test_claimed_soa_flag_cannot_replace_retained_adapter_provenance(native_pair, owned_root):
    suite, admission, original = native_pair
    row = deepcopy(original)
    receipt = row['native_receipts'][0]
    result = json.loads(Path(receipt['result']).read_text(encoding='utf-8'))
    result['provenance']['soa_monitor'] = False
    path = owned_root/'result.json'
    path.write_text(json.dumps(result), encoding='utf-8')
    receipt['result'] = str(path)
    receipt['raw'].append(str(path))
    with pytest.raises(gates.DependencyMissing, match='R6_ADAPTER_PROVENANCE_MISMATCH'):
        suite.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)


@pytest.mark.parametrize('key,value,reason', [('operating_point', {}, 'R6_RUN_BIAS_REQUIRED'),
    ('analysis', {'kind': 'ac', 'frequencies_hz': [59e9]}, 'R6_RUN_FREQUENCY_REQUIRED')])
def test_run_bias_and_analysis_declarations_must_match_actual_deck(native_pair, key, value, reason):
    suite, admission, original = native_pair
    row = deepcopy(original)
    row['native_receipts'][0][key] = value
    with pytest.raises(gates.DependencyMissing, match=reason):
        suite.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)


@pytest.mark.parametrize('index', [0, 1, 2, 3])
def test_each_engine_requires_both_op_and_complete_ac_coverage(native_pair, index):
    suite, admission, original = native_pair
    row = deepcopy(original)
    row['native_receipts'].pop(index)
    with pytest.raises(gates.DependencyMissing, match='R6_NATIVE_ANALYSIS_COVERAGE_REQUIRED'):
        suite.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)


@pytest.mark.parametrize('kind,command', [('op', 'op'), ('transient', 'tran 1e-12 1e-9'),
    ('continuous', 'ac dec 10 58000000000 62000000000'), ('linear', 'ac lin 3 58000000000 62000000000')])
def test_actual_analysis_parser_is_small_signal_only(kind, command):
    if kind in ('transient', 'continuous'):
        with pytest.raises(gates.DependencyMissing, match='R6_RUN_ANALYSIS_REQUIRED'):
            gates.native_rf_analysis(command+'\n', 'ngspice-47')
    else:
        result = gates.native_rf_analysis(command+'\n', 'ngspice-47')
        assert result['kind'] == ('op' if kind == 'op' else 'ac')


def counterfactual_run(original, owned_root, index):
    """Copy only owned negative-control inputs, preserving every native run."""
    row = deepcopy(original)
    receipt = row['native_receipts'][index]
    result = json.loads(Path(receipt['result']).read_text(encoding='utf-8'))
    paths = {}
    for key in ('source.cir', 'circuit.cir', 'native.log'):
        path = owned_root/key
        path.write_bytes(Path(result['raw_artifacts'][key]).read_bytes())
        result['raw_artifacts'][key] = str(path)
        paths[key] = path
    result_path = owned_root/'result.json'
    receipt['result'] = str(result_path)
    receipt['raw'].extend([str(result_path), *(str(p) for p in paths.values())])
    return row, receipt, result_path, result, paths


@pytest.mark.parametrize('index,mutation,reason', [
    (0, 'bias', 'R6_RUN_BIAS_REQUIRED'), (0, 'monitor', 'R6_NGSPICE_SOA_MONITOR_REQUIRED'),
    (0, 'exceedance', 'R6_NGSPICE_SOA_MONITOR_REQUIRED'),
    (1, 'frequency', 'R6_RUN_FREQUENCY_REQUIRED'), (3, 'frequency', 'R6_RUN_FREQUENCY_REQUIRED'),
    (0, 'model', 'R6_COMPATIBILITY_MODEL_MISMATCH'),
    (0, 'selft', 'R6_COMPATIBILITY_INSTANCE_REQUIRED'), (2, 'dtemp', 'R6_COMPATIBILITY_INSTANCE_REQUIRED')])
def test_changed_actual_inputs_cannot_be_hidden_by_valid_metadata(native_pair, owned_root, index, mutation, reason):
    suite, admission, original = native_pair
    row, receipt, result_path, result, paths = counterfactual_run(original, owned_root, index)
    if mutation in ('bias', 'selft', 'dtemp'):
        for key in ('source.cir', 'circuit.cir'):
            lines = paths[key].read_text(encoding='ascii').splitlines()
            if mutation == 'bias':
                lines = ['VB b 0 DC 0.9' if line.startswith('VB ') else line for line in lines]
            else:
                lines = [line+(' selft=0' if mutation == 'selft' else ' dtemp=20')
                         if line.startswith('XQ ') else line for line in lines]
            paths[key].write_text('\n'.join(lines)+'\n', encoding='ascii')
    elif mutation == 'monitor':
        paths['circuit.cir'].write_text(paths['circuit.cir'].read_text(encoding='ascii').replace('.options warn=1', ''), encoding='ascii')
    elif mutation == 'exceedance':
        with paths['native.log'].open('a', encoding='utf-8') as stream:
            stream.write('\nVce=1.7 has exceeded Vce_max=1.6\n')
    elif mutation == 'frequency':
        text = paths['circuit.cir'].read_text(encoding='ascii')
        paths['circuit.cir'].write_text(text.replace('58000000000', '59000000000').replace('62000000000', '61000000000'), encoding='ascii')
        receipt['analysis'] = dict(kind='ac', frequencies_hz=[59e9, 60e9, 61e9])
    else:
        copied_models = []
        for model in receipt['model_files']:
            path = owned_root/Path(model['path']).name
            path.write_bytes(Path(model['path']).read_bytes())
            if path.name == 'sg13g2_hbt_mod.lib':
                with path.open('a', encoding='latin1') as stream:
                    stream.write('\n* unreviewed card change\n')
            copied_models.append(dict(path=str(path), bytes=path.stat().st_size))
        result['provenance']['model_files'] = receipt['model_files'] = copied_models
    result_path.write_text(json.dumps(result), encoding='utf-8')
    with pytest.raises(gates.DependencyMissing, match=reason):
        suite.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)
