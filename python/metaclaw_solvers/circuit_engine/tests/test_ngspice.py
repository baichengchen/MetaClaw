"""Native plumbing and refusal controls, separate from analytic qualification."""
from pathlib import Path
import tempfile

import pytest

from metaclaw_solvers.circuit_engine import (ACAnalysis, DCAnalysis, HBAnalysis, NoiseAnalysis,
    OPAnalysis, PACAnalysis, PNoiseAnalysis, PSSHBAnalysis, PSSShootingAnalysis,
    TransientAnalysis, CircuitRunSpec, NgspiceAdapter, capability)
from metaclaw_solvers.circuit_engine.contracts import NGSPICE
from metaclaw_solvers.circuit_engine.netlist import Device, Netlist, serialize
from metaclaw_solvers.circuit_engine.ngspice import compile_deck, environment, model_closure


@pytest.fixture
def owned_root():
    root = Path('tmp/harp/handover/test-fixtures/L13')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='adapter-', dir=root) as directory:
        yield Path(directory)


def circuit(root):
    path = root/'source.cir'
    path.write_text(serialize(Netlist('Adapter RC', ('in', 'out'), (
        Device('V1', ('in', '0'), dc=1., ac=(1., 0.), pulse=(0., 1., 1e-6, 1e-7, 1e-7, 1e-5, 2e-5)),
        Device('R1', ('in', 'out'), value=1e3), Device('C1', ('out', '0'), value=1e-9)))), encoding='ascii')
    return path


@pytest.mark.parametrize('analysis', [HBAnalysis(), PSSHBAnalysis(), PSSShootingAnalysis(), PACAnalysis(), PNoiseAnalysis()])
def test_unadmitted_mode_never_launches(owned_root, analysis):
    adapter = NgspiceAdapter(owned_root/'artifacts', executable=owned_root/'absent.exe')
    result = adapter.run(CircuitRunSpec(analysis, owned_root/'absent.cir'))
    assert result.state == 'unsupported'
    assert result.diagnostics['code'] == 'unsupported_analysis'
    assert not result.vectors and not (owned_root/'artifacts').exists()


def test_capability_failure_is_preserved():
    assert capability(PSSShootingAnalysis())['status'] == 'failed'
    assert capability(TransientAnalysis(1e-8, 1e-6, 1e-8))['status'] == 'supported'


def test_environment_whitelist(monkeypatch):
    monkeypatch.setenv('TEST_SECRET_VALUE', 'must not inherit')
    monkeypatch.setenv('SPICEINIT', 'unreviewed')
    env = environment(NGSPICE)
    assert 'TEST_SECRET_VALUE' not in env and 'SPICEINIT' not in env and 'HOME' not in env
    assert env['OMP_NUM_THREADS'] == env['MKL_NUM_THREADS'] == env['OPENBLAS_NUM_THREADS'] == '8'


@pytest.mark.parametrize('analysis', [OPAnalysis(), DCAnalysis('V1', 0., 1., .25),
    ACAnalysis(1e3, 1e6, 10), NoiseAnalysis('out', 'V1', 1., 1e6, 5),
    TransientAnalysis(1e-8, 2e-6, 1e-8)])
def test_native_supported_modes_and_cleanup(owned_root, analysis):
    assert NGSPICE.is_file(), 'R1 native dependency is absent'
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(analysis, circuit(owned_root)))
    assert result.state == 'accepted', result.diagnostics
    assert result.vectors
    root = Path(result.raw_artifacts['result.json']).parent
    assert not (root/'work').exists()
    assert all(Path(result.raw_artifacts[name]).is_file() for name in
               ('circuit.cir', 'source.cir', 'stdout.log', 'stderr.log', 'output.raw', 'version.log'))
    assert 'ngspice-47' in result.provenance['version_text']
    assert result.provenance['command'][1:3] == ['-n', '-b']


def test_singular_failure_clears_native_numbers(owned_root):
    path = owned_root/'singular.cir'
    path.write_text(serialize(Netlist('Conflicting supplies', ('a',), (
        Device('V1', ('a', '0'), value=1.), Device('V2', ('a', '0'), value=2.)))), encoding='ascii')
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), path))
    assert result.state == 'failed', result.diagnostics
    assert not result.vectors and not result.ports
    assert 'singular' in Path(result.raw_artifacts['native.log']).read_text().lower()
    assert (Path(result.raw_artifacts['result.json']).parent/'work').is_dir()


def test_missing_output_is_failure_not_partial_result(owned_root):
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root),
        required_outputs=('v(nonexistent)',)))
    assert result.state == 'failed' and not result.vectors
    assert 'Missing required' in result.diagnostics['message']


def test_wall_limit_retains_failure(owned_root):
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root),
        limits={'wall_seconds': 1e-6, 'memory_bytes': 512*1024**2, 'artifact_bytes': 64*1024**2}))
    assert result.state == 'timeout' and not result.vectors
    assert Path(result.raw_artifacts['result.json']).is_file()


def test_bad_options_and_unbound_models_refuse_before_launch(owned_root):
    with pytest.raises(ValueError, match='Unadmitted'):
        compile_deck(CircuitRunSpec(OPAnalysis(), circuit(owned_root), options={'shell': 'echo'}))
    external = owned_root/'model.lib'
    external.write_text('.model test D (is=1e-14)\n', encoding='ascii')
    path = owned_root/'model.cir'
    path.write_text(serialize(Netlist('Unbound model', ('a',), (Device('D1', ('a', '0'), model='test'),),
        includes=(external.resolve().as_posix(),))), encoding='ascii')
    with pytest.raises(ValueError, match='model_manifest'):
        compile_deck(CircuitRunSpec(OPAnalysis(), path))


def test_model_closure_records_transitive_paths_and_sizes(owned_root):
    (owned_root/'child.lib').write_text('.model test D (is=1e-14)\n', encoding='ascii')
    (owned_root/'parent.lib').write_text('.lib typical\n.include "child.lib"\n.endl\n', encoding='ascii')
    rows = model_closure([owned_root/'parent.lib'])
    assert {Path(row['path']).name for row in rows} == {'parent.lib', 'child.lib'}
    assert all(row['bytes'] == Path(row['path']).stat().st_size for row in rows)
    (owned_root/'extensionless').write_text('.model test2 D (is=1e-14)\n', encoding='ascii')
    (owned_root/'parent.lib').write_text('.lib extensionless nominal\n', encoding='ascii')
    assert {Path(row['path']).name for row in model_closure([owned_root/'parent.lib'])} == {
        'parent.lib', 'extensionless'}


def test_osdi_loader_uses_native_unquoted_path_syntax(owned_root):
    module = NGSPICE.parent.parent/'lib/ngspice/psp103_nqs.osdi'
    deck, _ = compile_deck(CircuitRunSpec(OPAnalysis(), circuit(owned_root),
                                         model_manifest=(module,), osdi_files=(module,)))
    assert 'pre_osdi '+module.resolve().as_posix()+'\n' in deck
    assert 'pre_osdi "' not in deck


def test_invalid_capability_and_nonfinite_request_return_failed(owned_root):
    result = NgspiceAdapter(owned_root/'runs', capabilities_path=owned_root/'absent.json').run(
        CircuitRunSpec(OPAnalysis(), owned_root/'absent.cir'))
    assert result.state == 'failed' and result.diagnostics['code'] == 'capability_record_unavailable'
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root),
                                                               temperature_k=float('nan')))
    assert result.state == 'failed' and not result.vectors
    assert Path(result.raw_artifacts['result.json']).is_file()


def test_cancellation_prevents_native_launch(owned_root, monkeypatch):
    import metaclaw_solvers.circuit_engine.ngspice as module
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: pytest.fail('cancelled run launched'))
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root)),
                                                 cancel_check=lambda: True)
    assert result.state == 'failed' and result.diagnostics['exception'] == 'InterruptedError'


def test_exit_zero_warning_rejected_before_parsing(owned_root, monkeypatch):
    import metaclaw_solvers.circuit_engine.ngspice as module
    original = module.subprocess.Popen
    class Wrapped:
        def __init__(self, *args, **kwargs):
            self.inner = original(*args, **kwargs)
            self.cwd = Path(kwargs['cwd'])
        def __getattr__(self, key):
            return getattr(self.inner, key)
        def poll(self):
            code = self.inner.poll()
            if code is not None and self.cwd.joinpath('native.log').exists():
                with (self.cwd/'native.log').open('a') as stream:
                    stream.write('\nWarning: model parameter ignored\n')
            return code
    # Version probe also uses Popen internally; patch only the simulation launch.
    def spawn(args, **kwargs):
        return Wrapped(args, **kwargs) if '-b' in args else original(args, **kwargs)
    monkeypatch.setattr(module.subprocess, 'Popen', spawn)
    result = NgspiceAdapter(owned_root/'runs').run(CircuitRunSpec(OPAnalysis(), circuit(owned_root)))
    assert result.state == 'failed' and not result.vectors
    assert 'Warning' in result.diagnostics['message']


@pytest.mark.parametrize('value', [None, 0, 1, 'true', [], {}])
def test_soa_opt_in_requires_boolean(owned_root, value):
    with pytest.raises(ValueError, match='soa_monitor.*boolean'):
        NgspiceAdapter(owned_root/'runs', soa_monitor=value)
    with pytest.raises(ValueError, match='soa_monitor.*boolean'):
        compile_deck(CircuitRunSpec(OPAnalysis(), circuit(owned_root)), soa_monitor=value)


def test_soa_compile_opt_in_preserves_default_options(owned_root):
    spec = CircuitRunSpec(OPAnalysis(), circuit(owned_root))
    default, _ = compile_deck(spec)
    disabled, _ = compile_deck(spec, soa_monitor=False)
    enabled, _ = compile_deck(spec, soa_monitor=True)
    assert default == disabled
    assert 'warn=' not in default
    assert enabled == default.replace('.control\n', '.options warn=1\n.control\n', 1)
    assert '.options reltol=1e-8\n' in enabled
    with pytest.raises(ValueError, match='Unadmitted ngspice option warn'):
        compile_deck(CircuitRunSpec(OPAnalysis(), circuit(owned_root), options={'warn': 0}),
                     soa_monitor=True)


@pytest.mark.parametrize('vbe,vce,rating', [(.85, 1.2, None), (-1.7, 1.2, 'Vbe'),
                                           (.65, 1.7, 'Vce'), (-1., 4.2, 'Vbc')])
def test_native_soa_voltage_controls_retain_exit_zero_diagnostics(owned_root, vbe, vce, rating):
    from metaclaw_solvers.circuit_engine import rf_admission as rf
    library = rf.copy_vbic_diagnostic_library(rf.MODEL, owned_root/'cards/ngspice/models',
                                             {'xrbi': .9, 'xrci': .245, 'xrbp': .245})
    source = owned_root/'soa.cir'
    source.write_text(serialize(Netlist('Native SOA control', ('b', 'c'), (
        Device('VB', ('b', '0'), dc=vbe), Device('VC', ('c', '0'), dc=vce),
        Device('XQ', ('c', 'b', '0', '0'), model='npn13G2', parameters=(('Nx', 4), ('sw_nqs', 1)))),
        libraries=((library.as_posix(), 'hbt_typ'),))), encoding='ascii')
    spec = CircuitRunSpec(OPAnalysis(), source, model_manifest=(library,), temperature_k=300.15,
                         corner='hbt_typ', options={'reltol': 1e-9, 'abstol': 1e-14})
    for enabled in (False, True):
        result = NgspiceAdapter(owned_root/'runs', soa_monitor=enabled).run(spec)
        assert result.provenance['soa_monitor'] is enabled
        assert result.provenance['exit_code'] == 0
        deck = Path(result.raw_artifacts['circuit.cir']).read_text(encoding='ascii')
        log = Path(result.raw_artifacts['native.log']).read_text(encoding='utf-8')
        assert ('.options warn=1\n' in deck) is enabled
        if enabled and rating is not None:
            assert result.state == 'failed', result.diagnostics
            assert not result.vectors and not result.ports
            assert f'|{rating}|=' in log and 'has exceeded' in log
            diagnostics = result.provenance['soa_diagnostics']
            assert any(f'|{rating}|=' in line for line in diagnostics)
            assert all(line in result.diagnostics['message'] for line in diagnostics)
            assert (Path(result.raw_artifacts['result.json']).parent/'work').is_dir()
        else:
            assert result.state == 'accepted', result.diagnostics
            assert result.vectors
            assert 'has exceeded' not in log
