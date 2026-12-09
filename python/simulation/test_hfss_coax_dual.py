"""No-launch dual-sweep contracts; synthetic profiles prove parser behavior only."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import coax_coupling as coax
from simulation.adapters.hfss_construction import coax_dual_resources as resources
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.adapters.hfss_construction.setups import _verify_saved_sweeps
from simulation.simir import validate_simir


def source():
    return json.loads((Path(__file__).parent/'fixtures/coax_coupling_dual_mesh0.json').read_text())


def profile():
    # Use retained vendor adaptive/process formatting, then explicit synthetic
    # sweep observations. This fixture is never presented as native execution.
    raw=(Path(__file__).parent/'tests/fixtures/canonical-design/v242-manual-discrete9.prof').read_text()
    head=raw.split('  Frequency Sweep',1)[0].replace('study_design','coax_full_network').replace('77GHz','14.01GHz')
    summary=raw[raw.index('  Simulation Summary'):].replace('study_design','coax_full_network')
    lines=[head,'  Solution - ObservationFields   Discrete HFSS Frequency Sweep, Time: fixture',
        '  From 0.1GHz to 14GHz, 8 Frequencies']
    for f in source()['metadata']['coax_coupling']['observation_frequencies_hz']:
        lines.extend([f'  Frequency - {f}Hz   fixture',
            '  Matrix Solve   00:00:00 Type: DCA, Cores: 4, Matrix size: 10',
            '  Field Recovery   00:00:00 Excitations: 2, Disk: 1 MB'])
    lines.extend(['  Solution - ObservationFields   Elapsed Time: 00:00:01',
        '  Solution - AllHarmonics   Interpolating HFSS Frequency Sweep, Time: fixture',
        '  Frequency: 14.01GHz has already been solved',
        '  Basis Element # 1, Frequency: 14.01GHz; Additional basis points are needed before the interpolation error can be computed.',
        '  Frequency - 3GHz   fixture',
        '  Matrix Solve   00:00:00 Type: DCA, Cores: 4, Matrix size: 10',
        '  Field Recovery   00:00:00 Excitations: 2, Disk: 1 MB',
        '  Basis Element # 2, Frequency: 3GHz; Scattering matrix quantities converged; Passive within tolerance',
        '  Solution - AllHarmonics   Elapsed Time: 00:00:01',
        '  Interpolating sweep converged and is passive',summary])
    return '\n'.join(lines).encode('latin-1')


def assess(raw=None, contract=None):
    contract=contract or resources.from_study(source()['studies'][0],excitation_count=2)
    return load_backend().assess_fresh_canary_resource_profile(profile() if raw is None else raw,
        expected_project='CanonicalDesign',expected_design='HFSSDesign1',expected_setup='coax_full_network',
        expected_frequency='14.01GHz',minimum_adaptive_passes=2,discrete_profile_contract=contract)


def test_exact_source_and_separate_resource_phases():
    s=source(); assert not validate_simir(s)
    assert coax.plan(s)['accepted']
    assert coax.plan(s)['profile']==coax.DUAL_PROFILE
    h=load_backend();assert not h.frequency_sweep_errors(s)
    assert len(h.valid_frequency_sweeps_for_study(s['studies'][0]))==2
    result=assess();assert result['accepted'],result['errors']
    observed=result['observed']['discrete_sweep']
    assert len(observed['direct_saved_field_phase']['matrix_rows'])==8
    assert len(observed['interpolating_phase']['matrix_rows'])==1
    assert not observed['interpolating_phase']['direct_fullfield_solution_at_every_output']
    assert not observed['scientific_validation_verified']
    changed=deepcopy(s);changed['studies'][0]['sweeps'].reverse()
    assert not coax.plan(changed)['accepted']


def test_distinct_second_order_source_policy_preserves_other_gates():
    s=source();s['metadata']['coax_coupling']['numerical_accuracy']=coax.second_order_hints()
    policy=s['studies'][0]['solver_hints']['evidence_policy'];policy.update(basis_order=2,max_delta_s=1e-5)
    assert coax.plan(s)['accepted'] and coax.plan(s)['profile']==coax.DUAL_P2_PROFILE
    assert coax.second_order_setup_properties(s)=={'PortAccuracy':.25}
    for key,value in [('basis_order',1),('max_delta_s',.005)]:
        changed=deepcopy(s);changed['studies'][0]['solver_hints']['evidence_policy'][key]=value
        assert not coax.plan(changed)['accepted']
    changed=deepcopy(s);changed['studies'][0]['mesh']['local_refinements'][0]['inside_selection']=True
    assert not coax.plan(changed)['accepted']


def test_second_order_port_accuracy_saved_readback_is_semantic_and_fails_closed(monkeypatch,second_order_scratch):
    from simulation.adapters.hfss_construction import setups
    props={'Frequency':'14.01GHz','PortAccuracy':'0.250000','BasisOrder':'2','MaxDeltaS':'1e-5'}
    monkeypatch.setattr(setups,'_saved_setup_tree',lambda raw:{'coax_full_network':dict(properties=props,children=[])})
    path=second_order_scratch/'saved.aedt';path.write_bytes(b'synthetic saved property regression, no native execution')
    records=[dict(setup='coax_full_network',frequency_expression='14010MHz',frequency_sweeps=[],
        setup_policy=dict(expected_props={'PortAccuracy':.25,'BasisOrder':2,'MaxDeltaS':1e-5}))]
    assert setups.verify_saved_setups(path,records)['verified']
    for value in ['.5','nan','1e-999']:
        props['PortAccuracy']=value
        with pytest.raises(RuntimeError):setups.verify_saved_setups(path,records)


@pytest.fixture
def second_order_scratch():
    import tempfile
    scratch=Path(__file__).parents[2]/'tmp';scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-p2-standalone-',dir=scratch) as directory:
        yield Path(directory)


def test_second_order_generated_runner_isolated_preflight(second_order_scratch):
    import os,subprocess,sys
    from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
    tmp_path=second_order_scratch
    s=source();s['metadata']['coax_coupling']['numerical_accuracy']=coax.second_order_hints()
    s['studies'][0]['solver_hints']['evidence_policy'].update(basis_order=2,max_delta_s=1e-5)
    (tmp_path/'source.json').write_text(json.dumps(s))
    (tmp_path/'runner.py').write_text(render_hfss_pyaedt_script(),encoding='utf-8')
    code='''import importlib.util,json,sys
from pathlib import Path
root=Path.cwd();spec=importlib.util.spec_from_file_location('generated',root/'runner.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.main(['--input',str(root/'source.json'),'--project',str(root/'p.aedt'),'--preflight','--version','2024.2','--evidence-dir',str(root/'e')])
report=module.native_data.loads((root/'e/hfss-run-report.yaml').read_bytes());checks={v['name']:v for v in report['checks']}
for name in ['generic_native_solve_profile_admissible','setup_lowering_contracts_valid','outputs_lowering_valid','source_boundary_lowering_valid']:assert checks[name]['success'],checks[name]
assert not any(n=='simulation' or n.startswith('simulation.') for n in sys.modules)
print('isolated second-order preflight passed; no native launch')
'''
    result=subprocess.run([sys.executable,'-S','-c',code],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=''),capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    changed=deepcopy(s);changed['studies'][0]['mesh']['local_refinements'][0]['inside_selection']=True
    assert not coax.plan(changed)['accepted']


@pytest.mark.parametrize('before,after',[
    ('Frequency: 14.01GHz has already been solved','Frequency: 1GHz has already been solved'),
    ('Frequency - 3GHz','Frequency - 15GHz'),('Frequency - 3GHz','Frequency - nanGHz'),
    ('Frequency - 3GHz','Frequency - 1e-999GHz'),
    ('Solution - AllHarmonics   Interpolating','Solution - Unknown   Interpolating'),
    ('Solution - AllHarmonics   Elapsed','Not completed - AllHarmonics   Elapsed'),
    ('Matrix size: 10','Matrix size: 10, not converged'),
    ('Interpolating sweep converged and is passive','Interpolating sweep not converged'),
    ('Scattering matrix quantities converged; Passive within tolerance','Secondary solver criterion is not converged'),
    ('Basis Element # 2','Basis Element # 3'),
])
def test_interpolating_profile_drift_refuses(before,after):
    raw=profile().decode('latin-1'); assert before in raw
    assert not assess(raw.replace(before,after).encode('latin-1'))['accepted']


@pytest.mark.parametrize('before,after',[
    ('Cores: 4','Cores: 8'),('Excitations: 2','Excitations: 1'),
    ('  Matrix Solve','  Missing Matrix'),('  Field Recovery','  Missing Recovery'),
])
def test_interpolation_only_resource_mutations_refuse(before,after):
    raw=profile().decode('latin-1');head,tail=raw.split('  Solution - AllHarmonics',1)
    assert not assess((head+'  Solution - AllHarmonics'+tail.replace(before,after,1)).encode('latin-1'))['accepted']


def test_intermediate_unconverged_basis_is_retained_until_positive_terminal_decision():
    raw=profile().decode('latin-1').replace(
        'Additional basis points are needed before the interpolation error can be computed.',
        'Gamma Error = 0.018%; Secondary solver criterion is not converged')
    result=assess(raw.encode('latin-1'));assert result['accepted'],result['errors']
    phase=result['observed']['discrete_sweep']['interpolating_phase']
    assert phase['terminal_converged_and_passive']
    assert 'not converged' in phase['basis_elements'][0]['native_status']


def test_native_sweep_lowering_and_serialized_readback_units():
    class Sweep:
        name='AllHarmonics'
        calls=[]
        props={}
        def update(self):return True
        def add_subrange(self,*args,**kwargs): self.calls.append((args,kwargs));return True
    native=Sweep();calls=[]
    def create(**kwargs):calls.append(kwargs);return native
    s=source();study=s['studies'][0]
    record=coax.create_interpolating_sweep(SimpleNamespace(create_linear_step_sweep=create),
        SimpleNamespace(name=study['id']),study,coax.normalized_dual_sweeps(study)[1])
    assert native.props['InterpTolerance']==.1 and native.props['InterpMaxSolns']==16
    assert calls[0]['step_size']==calls[0]['stop_frequency']-calls[0]['start_frequency']
    assert len(native.calls)==49 and all(v[0][0]=='LinearStep' for v in native.calls)
    freqs=record['frequencies_hz']
    saved=dict(name='AllHarmonics',properties=dict(Type='Interpolating',IsEnabled='true',
        SaveFields='false',SaveRadFields='false',RangeType='LinearStep',
        RangeStart='100MHz',RangeEnd=str(freqs[1]/1e6)+'MHz',RangeStep=str((freqs[1]-freqs[0])/1e6)+'MHz',InterpTolerance='1e-1',InterpMaxSolns='16'),
        children=[dict(name='SweepRanges',properties={},children=[dict(name='Subrange',children=[],
            properties=dict(RangeType='LinearStep',RangeStart=str(first/1e6)+'MHz',
                RangeEnd=str(last)+'Hz',RangeStep=str(last-first)+'Hz')) for first,last in zip(freqs[1:-1],freqs[2:])])])
    assert coax.verify_saved_interpolating_sweep(record,saved)['verified']
    full=dict(name=study['id'],children=[dict(name='Sweeps',children=[saved])])
    assert _verify_saved_sweeps(dict(setup=study['id'],frequency_sweeps=[record]),full)[0]['verified']
    for key,value in [('InterpTolerance','nan'),('InterpTolerance','1e-999'),('InterpTolerance','.2'),
        ('InterpMaxSolns','17'),('RangeEnd','14GHz'),('RangeStart','nanHz'),('RangeStart','1e-999Hz'),
        ('RangeType','SinglePoints'),('RangeStep','0Hz'),('RangeStep','1e-999Hz')]:
        changed=deepcopy(saved);changed['properties'][key]=value
        with pytest.raises(ValueError):coax.verify_saved_interpolating_sweep(record,changed)
    changed=deepcopy(saved);changed['children'][0]['children'][0]['properties']['RangeType']='SinglePoints'
    with pytest.raises(ValueError):coax.verify_saved_interpolating_sweep(record,changed)
