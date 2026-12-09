"""Native Xyce plumbing and negative controls; no device-physics qualification."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine.contracts import (ACAnalysis, DCAnalysis,
    HBAnalysis, NoiseAnalysis, OPAnalysis, PACAnalysis, PNoiseAnalysis,
    PSSHBAnalysis, PSSShootingAnalysis, TransientAnalysis, CircuitRunSpec)
from metaclaw_solvers.circuit_engine.netlist import Device, Netlist, serialize
from metaclaw_solvers.circuit_engine.pss import SineDrive
from metaclaw_solvers.circuit_engine.xyce import (XYCE, XyceAdapter, compile_deck,
    parse_prn, probe_capabilities)


@pytest.fixture
def owned_root():
    root = Path('tmp/harp/handover/test-fixtures/L29')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='xyce-', dir=root) as directory:
        yield Path(directory)


def circuit(root):
    path = root/'source.cir'
    path.write_text(serialize(Netlist('Xyce RC test', ('in', 'out'), (
        Device('V1', ('in', '0'), dc=1., ac=(1., 0.)),
        Device('R1', ('in', 'out'), value=1000.),
        Device('C1', ('out', '0'), value=1e-9)))), encoding='ascii')
    return path


@pytest.mark.parametrize('analysis', [NoiseAnalysis('out', 'V1', 1., 1e6),
    PSSHBAnalysis(), PSSShootingAnalysis(), PACAnalysis(), PNoiseAnalysis()])
def test_unprobed_analyses_refuse_without_native_launch(owned_root, analysis):
    result = XyceAdapter(owned_root/'runs', executable=owned_root/'absent.exe').run(
        CircuitRunSpec(analysis, owned_root/'absent.cir', engine='xyce'))
    assert result.state == 'unsupported'
    assert result.diagnostics['code'] == 'unsupported_analysis'
    assert not result.vectors and not (owned_root/'runs').exists()


@pytest.mark.parametrize('drives,options', [
    ((), {}),
    ((SineDrive('V1', 0., 1., 1000.), SineDrive('I1', 0., .001, 2000.)), {}),
    ((SineDrive('V1', 0., 1., 1000.),), {'hb_frequency_hz': 2000.}),
    ((SineDrive('V1', 0., 1., 1000.),), {'hb_oversample': 2}),
])
def test_unprobed_hb_modes_refuse_before_input_access(owned_root, drives, options):
    result = XyceAdapter(owned_root/'runs', executable=owned_root/'absent.exe').run(
        CircuitRunSpec(HBAnalysis(), owned_root/'absent.cir', engine='xyce', options=options), drives=drives)
    assert result.state == 'unsupported' and result.diagnostics['code'] == 'unsupported_analysis'
    assert not (owned_root/'runs').exists()


@pytest.mark.parametrize('analysis', [OPAnalysis(), DCAnalysis('V1', 0., 1., .25),
    ACAnalysis(1e3, 1e6, 10), ACAnalysis(1e3, 1e6, 4, 'lin'),
    ACAnalysis(1e3, 8e3, 3, 'oct'), TransientAnalysis(1e-7, 2e-5, 1e-7)])
def test_native_supported_modes_and_cleanup(owned_root, analysis):
    assert XYCE.is_file(), 'L29 native dependency absent'
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(analysis, circuit(owned_root), engine='xyce'))
    assert result.state == 'accepted', result.diagnostics
    assert result.vectors
    assert 'XyceNF Release 7.10.0' in result.provenance['version_text']
    root = Path(result.raw_artifacts['result.json']).parent
    assert not (root/'work').exists()
    assert all(Path(result.raw_artifacts[key]).is_file() for key in
               ('circuit.cir', 'source.cir', 'version.log', 'native.log', 'stdout.log', 'stderr.log'))
    if isinstance(analysis, ACAnalysis):
        frequency = result.spectra['frequency']
        np.testing.assert_allclose(result.nodes['v(out)'], 1/(1+2j*np.pi*frequency*1e-6), rtol=1e-10)


def test_hb_fourier_coefficients_and_output_density_are_distinct(owned_root):
    source = circuit(owned_root)
    adapter = XyceAdapter(owned_root/'runs')
    drive = (SineDrive('V1', .5, .2, 1000.),)
    base = CircuitRunSpec(HBAnalysis(), source, engine='xyce', options={
        'hb_harmonics': 5, 'hb_reltol': 1e-9, 'hb_abstol': 1e-12,
        'hb_rhstol': 1e-10, 'hb_startup_periods': 16})
    coarse = adapter.run(base, drives=drive)
    fine = adapter.run(replace(base, options=dict(base.options, hb_num_time_points=101)), drives=drive)
    assert coarse.state == fine.state == 'accepted', (coarse.diagnostics, fine.diagnostics)
    axis = coarse.spectra['frequency']
    np.testing.assert_array_equal(axis, np.arange(-5, 6)*1000.)
    index = int(np.flatnonzero(axis == 1000.)[0])
    np.testing.assert_allclose(coarse.nodes['v(in)'][index], -.1j, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(coarse.nodes['v(out)'][index], -.1j/(1+2j*np.pi*.001), rtol=1e-10)
    assert coarse.nodes['v(in)'][5] == pytest.approx(.5, abs=1e-10)
    np.testing.assert_allclose(coarse.nodes['v(out)'], fine.nodes['v(out)'], atol=1e-12)
    assert len(coarse.spectra['hb_td:time']) == 11
    assert len(fine.spectra['hb_td:time']) == 101
    deck = Path(fine.raw_artifacts['circuit.cir']).read_text()
    assert 'numtpts=101' in deck and 'rhstol=' in deck
    assert 'startupperiods=16' in deck and '.options device temp=' in deck


def test_capability_probe_uses_native_mode_receipts(owned_root):
    records = probe_capabilities(owned_root/'probe')
    for key in ('op', 'dc', 'ac', 'tran', 'hb'):
        assert records[key]['status'] == 'supported', records[key]
        assert Path(records[key]['raw_artifacts']['result.json']).is_file()
    for key in ('autonomous_hb', 'multitone_hb', 'aft_oversampling', 'pss_hb', 'pnoise'):
        assert records[key]['status'] == 'unsupported'


@pytest.mark.parametrize('content', [
    'Index FREQ Re(V(A)) Im(V(A))\n0 1 1 0\n',
    'Index FREQ Re(V(A))\n0 1 1\nEnd of Xyce(TM) Simulation\n',
    'Index FREQ Im(V(A))\n0 1 1\nEnd of Xyce(TM) Simulation\n',
    'Index FREQ V(A)\n1 1 1\nEnd of Xyce(TM) Simulation\n',
    'Index FREQ V(A)\n0 1 nan\nEnd of Xyce(TM) Simulation\n',
    'Index FREQ V(A)\n0 1 1\n1 2\nEnd of Xyce(TM) Simulation\n',
])
def test_parser_rejects_partial_corrupt_or_unpaired_tables(owned_root, content):
    path = owned_root/'broken.prn'; path.write_text(content, encoding='ascii')
    with pytest.raises(ValueError): parse_prn(path)


def test_failure_and_timeout_never_expose_partial_vectors(owned_root):
    source = circuit(owned_root)
    adapter = XyceAdapter(owned_root/'runs')
    result = adapter.run(CircuitRunSpec(OPAnalysis(), source, engine='xyce', required_outputs=('v(absent)',)))
    assert result.state == 'failed' and not result.vectors and not result.ports
    assert (Path(result.raw_artifacts['result.json']).parent/'work').is_dir()
    result = adapter.run(CircuitRunSpec(OPAnalysis(), source, engine='xyce',
        limits=dict(wall_seconds=1e-6, memory_bytes=512*1024**2, artifact_bytes=64*1024**2)))
    assert result.state == 'timeout' and not result.vectors
    assert Path(result.raw_artifacts['result.json']).is_file()


def test_cancellation_before_launch(owned_root, monkeypatch):
    import metaclaw_solvers.circuit_engine.xyce as module
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: pytest.fail('Cancelled run launched'))
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root), engine='xyce'), cancel_check=lambda: True)
    assert result.state == 'failed' and result.diagnostics['exception'] == 'InterruptedError'
    assert not result.vectors


def test_cancellation_kills_only_the_owned_simulation(owned_root, monkeypatch):
    import metaclaw_solvers.circuit_engine.xyce as module
    original = module._kill_owned
    killed, calls = [], []
    def kill(process):
        killed.append(process.pid); original(process)
    def cancel():
        calls.append(None)
        return len(calls) >= 4
    monkeypatch.setattr(module, '_kill_owned', kill)
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(
        TransientAnalysis(1e-9, 1e-4, 1e-9), circuit(owned_root), engine='xyce'), cancel_check=cancel)
    assert result.state == 'failed' and result.diagnostics['exception'] == 'InterruptedError'
    assert len(killed) == 1 and not result.vectors
    assert Path(result.raw_artifacts['result.json']).is_file()


@pytest.mark.parametrize('bound', ['memory_bytes', 'artifact_bytes'])
def test_resource_limits_reject_and_clear_vectors(owned_root, bound):
    limits = dict(wall_seconds=15., memory_bytes=512*1024**2, artifact_bytes=64*1024**2)
    limits[bound] = 1
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(
        TransientAnalysis(1e-9, 1e-4, 1e-9), circuit(owned_root), engine='xyce', limits=limits))
    assert result.state == 'failed' and not result.vectors
    assert ('memory limit' if bound == 'memory_bytes' else 'artifact limit') in result.diagnostics['message']
    assert Path(result.raw_artifacts['result.json']).is_file()


@pytest.mark.parametrize('mutation', ['frequency', 'conjugacy', 'td_count'])
def test_hb_corruption_does_not_return_plausible_partial_data(owned_root, monkeypatch, mutation):
    import metaclaw_solvers.circuit_engine.xyce as module
    original = module.parse_prn
    def parse(path):
        data = original(path)
        if str(path).endswith('.HB.FD.prn'):
            if mutation == 'frequency': data['frequency'][0] += 1.
            if mutation == 'conjugacy': data['v(out)'][0] += .1j
        elif str(path).endswith('.HB.TD.prn') and mutation == 'td_count':
            data = {key: values[:-1] for key, values in data.items()}
        return data
    monkeypatch.setattr(module, 'parse_prn', parse)
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(HBAnalysis(), circuit(owned_root),
        engine='xyce', options={'hb_harmonics': 3}), drives=(SineDrive('V1', 0., 1., 1000.),))
    assert result.state == 'failed' and not result.vectors and not result.ports
    assert Path(result.raw_artifacts['circuit.cir.HB.FD.prn']).is_file()


def test_zero_exit_warning_is_failure(owned_root, monkeypatch):
    import metaclaw_solvers.circuit_engine.xyce as module
    original = module.subprocess.Popen
    class Wrapped:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs); self.cwd = Path(kwargs['cwd'])
        def __getattr__(self, key): return getattr(self.inner, key)
        def poll(self):
            code = self.inner.poll()
            if code is not None:
                with (self.cwd/'native.log').open('a') as stream: stream.write('\nWarning: model parameter ignored\n')
            return code
    def spawn(args, **kwargs):
        return Wrapped(args, **kwargs) if '-l' in args else original(args, **kwargs)
    monkeypatch.setattr(module.subprocess, 'Popen', spawn)
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root), engine='xyce'))
    assert result.state == 'failed' and not result.vectors
    assert 'Warning' in result.diagnostics['message']


@pytest.mark.parametrize('options', [{'shell': 'echo'}, {'hb_harmonics': 0},
    {'hb_harmonics': 256}, {'hb_num_time_points': 3}, {'hb_reltol': float('nan')},
    {'hb_rhstol': 1e-10, 'hb_rhs_tol': 1e-10}])
def test_unbounded_or_unadmitted_options_refuse(owned_root, options):
    with pytest.raises(ValueError):
        compile_deck(CircuitRunSpec(HBAnalysis(), circuit(owned_root), engine='xyce', options=options),
            drives=(SineDrive('V1', 0., 1., 1000.),))


def test_unbound_models_and_wrong_engine_refuse(owned_root):
    external = (owned_root/'model.lib').resolve(); external.write_text('.model test D (is=1e-14)\n', encoding='ascii')
    source = owned_root/'external.cir'
    source.write_text(serialize(Netlist('Unbound external', ('a',), (Device('D1', ('a', '0'), model='test'),),
        includes=(external.as_posix(),))), encoding='ascii')
    with pytest.raises(ValueError, match='model_manifest'):
        compile_deck(CircuitRunSpec(OPAnalysis(), source, engine='xyce'))
    result = XyceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), source))
    assert result.state == 'unsupported' and not (owned_root/'runs').exists()


def soa_warning_text():
    return ''.join(
        'Netlist warning in file\n D:/owned fixture/models/sg13g2_hbt_mod.lib\n'
        ' at or near line 49\n'
        f' No model parameter {name} found for model NPN13G2_NX_VBIC of type NPN,\n'
        ' parameter ignored.\n' for name in ('VBE_MAX', 'VBC_MAX', 'VCE_MAX'))


def inject_native_log(monkeypatch, text):
    import metaclaw_solvers.circuit_engine.xyce as module
    original = module.subprocess.Popen
    class Wrapped:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs)
            self.cwd, self.injected = Path(kwargs['cwd']), False
        def __getattr__(self, key): return getattr(self.inner, key)
        def poll(self):
            code = self.inner.poll()
            if code is not None and not self.injected:
                with (self.cwd/'native.log').open('a') as stream:
                    stream.write('\n'+text)
                self.injected = True
            return code
    def spawn(args, **kwargs):
        return Wrapped(args, **kwargs) if '-l' in args else original(args, **kwargs)
    monkeypatch.setattr(module.subprocess, 'Popen', spawn)


def test_soa_policy_accepts_only_explicit_loss_and_preserves_warning_text(owned_root, monkeypatch):
    warnings = soa_warning_text()
    inject_native_log(monkeypatch, warnings)
    result = XyceAdapter(owned_root/'runs', allow_npn13g2_soa_warnings=True).run(
        CircuitRunSpec(OPAnalysis(), circuit(owned_root), engine='xyce'))
    assert result.state == 'accepted', result.diagnostics
    assert result.vectors and result.provenance['soa_monitoring_lost'] is True
    assert result.provenance['warning_policy'] == 'npn13g2_soa_monitoring_loss'
    assert len(result.provenance['soa_warning_texts']) == 3
    assert ''.join(result.provenance['soa_warning_texts']) == warnings
    receipt = json.loads(Path(result.raw_artifacts['result.json']).read_text())
    assert receipt['provenance']['soa_warning_texts'] == result.provenance['soa_warning_texts']
    assert receipt['provenance']['soa_monitoring_lost'] is True
    assert warnings in Path(result.raw_artifacts['native.log']).read_text()
    assert not (Path(result.raw_artifacts['result.json']).parent/'work').exists()


@pytest.mark.parametrize('mutation', ['absent_opt_in', 'explicit_false', 'fourth_warning',
    'unpunctuated_warning', 'changed_text', 'changed_model', 'missing_warning',
    'duplicate_warning', 'extra_error'])
def test_soa_policy_refuses_unreviewed_diagnostics(owned_root, monkeypatch, mutation):
    warnings = soa_warning_text()
    options = {'allow_npn13g2_soa_warnings': True}
    if mutation == 'absent_opt_in': options = {}
    if mutation == 'explicit_false': options['allow_npn13g2_soa_warnings'] = False
    if mutation == 'fourth_warning': warnings += 'Warning: fourth model parameter ignored\n'
    if mutation == 'unpunctuated_warning': warnings += 'Netlist warning in file other.lib: changed topology\n'
    if mutation == 'changed_text': warnings = warnings.replace('parameter ignored.', 'rating ignored.', 1)
    if mutation == 'changed_model': warnings = warnings.replace('NPN13G2_NX_VBIC', 'OTHER_NPN', 1)
    if mutation == 'missing_warning': warnings = warnings[:warnings.rfind('Netlist warning in file')]
    if mutation == 'duplicate_warning': warnings += warnings[:warnings.find('Netlist warning in file', 1)]
    if mutation == 'extra_error': warnings += 'Fatal: unavailable model\n'
    inject_native_log(monkeypatch, warnings)
    result = XyceAdapter(owned_root/'runs', **options).run(
        CircuitRunSpec(OPAnalysis(), circuit(owned_root), engine='xyce'))
    assert result.state == 'failed' and not result.vectors and not result.ports
    assert 'Native diagnostic rejected' in result.diagnostics['message']
    assert warnings in Path(result.raw_artifacts['native.log']).read_text()
    assert (Path(result.raw_artifacts['result.json']).parent/'work').is_dir()


def test_soa_opt_in_without_warning_does_not_claim_monitoring_loss(owned_root):
    result = XyceAdapter(owned_root/'runs', allow_npn13g2_soa_warnings=True).run(
        CircuitRunSpec(OPAnalysis(), circuit(owned_root), engine='xyce'))
    assert result.state == 'accepted', result.diagnostics
    assert result.provenance['soa_monitoring_lost'] is False
    assert result.provenance['soa_warning_texts'] == []


@pytest.mark.parametrize('value', [1, 0, 'true', 'false', None, {}])
def test_soa_policy_requires_literal_boolean(owned_root, value):
    with pytest.raises(ValueError, match='explicit bool'):
        XyceAdapter(owned_root/'runs', allow_npn13g2_soa_warnings=value)
    assert not (owned_root/'runs').exists()
