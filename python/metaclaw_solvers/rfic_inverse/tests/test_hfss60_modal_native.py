from copy import deepcopy
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as native
from metaclaw_solvers.rfic_inverse import hfss60_modal_calibration as model
from simulation.adapters.hfss_construction import modal_calibration_ports as ports


def request():
    policy=native.resource_binding()
    start=datetime(2026,9,26,tzinfo=timezone.utc)
    controls=native.controls_for_slot('A',start)
    return native.build_request('A',created_at=start.isoformat(),controls=controls,resource_policy=policy)



def case(design):
    doc=request();source=doc['metadata']['canonical_design']['request']
    result=native.build_case(design,created_at=source['lowering_options']['created_at'],resource_policy=source['resource_policy'])
    result['metadata']['canonical_design']=deepcopy(doc['metadata']['canonical_design'])
    return result


@pytest.mark.parametrize('design',['A','B'])
def test_closed_case_simir_codec_adapter_and_mode_lines(design):
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    value=case(design)
    assert yaml_io.loads(yaml_io.dumps(value))==value
    assert HfssPyaedtAdapter().assess(value).compatible
    assert ports.contract(value)==model.fixture(design)
    for side in ('L','R'):assert ports.arguments(side)==model.wave_port_arguments(side)
    assert value['studies'][0]['solver_hints']['evidence_policy']['max_delta_s']==.005


def test_reconstruction_rejects_geometry_modes_budget_and_extra_callback():
    value=request();native.validate_input(value)
    for mutation in (
        lambda d:d['nodes'][0]['geometry']['parameters']['size'].__setitem__(0,6.1),
        lambda d:d['excitations'][0]['waveform'].__setitem__('modes',1),
        lambda d:d['metadata']['canonical_design']['request']['execution']['budget'].__setitem__('wall_seconds',4801),
        lambda d:d['metadata']['canonical_design']['request'].__setitem__('callback','external.module'),
    ):
        altered=deepcopy(value);mutation(altered)
        with pytest.raises((ValueError,KeyError)):native.validate_input(altered)


class Sources:
    def __init__(self,scene):self.scene=scene;self.assignment=model.source_assignments(scene,0)
    def GetAllSources(self):return [n.split(':')[0] for n in reversed(self.scene['source_order'])]
    def GetAllSourceModes(self):return [n.split(':')[1] for n in reversed(self.scene['source_order'])]
    def GetAllSourceMagnitudes(self):return [self.assignment[n][0] for n in reversed(self.scene['source_order'])]
    def GetAllSourcePhases(self):return [self.assignment[n][1] for n in reversed(self.scene['source_order'])]
    def GetIncludePortPostProcessing(self):return False


def source_app(scene,directory):
    app=SimpleNamespace(osolution=Sources(scene))
    raw=[]
    for n in reversed(scene['source_order']):raw.extend([n,'Lumped Port' if n=='P:1' else 'Wave Port'])
    app.oboundary=SimpleNamespace(GetExcitations=lambda:raw)
    def edit(assignment,**kwargs):
        assert kwargs==dict(include_port_post_processing=False,max_available_power=None,use_incident_voltage=False)
        app.osolution.assignment=assignment;return True
    app.edit_sources=edit
    from metaclaw_solvers.rfic_inverse.tests.modal_source_fixture import attach
    return attach(app,scene,directory,lambda:app.osolution.assignment)


@pytest.mark.parametrize('design',['A','B'])
def test_multimode_source_names_modes_actual_power_phase_and_order(design,tmp_path):
    value=case(design);scene=model.fixture(design);app=source_app(scene,tmp_path)
    for i,name in enumerate(scene['source_order']):
        result=ports.set_sources(app,value,i)
        assert result['assignments'][name]==['1W','0deg']
        assert result['source_order']==scene['source_order']
    app.osolution.assignment[scene['source_order'][-1]]=('1W','180deg')
    with pytest.raises(ValueError,match='state differs'):ports.source_readback(app,value,len(scene['source_order'])-1)
    app.osolution.GetAllSourceModes=lambda:['1']*len(scene['source_order'])
    with pytest.raises(ValueError,match='counts'):ports.source_readback(app,value,0)


def test_generic_multimode_refusal_unchanged():
    from simulation.adapters.hfss_construction.ports import apply_declared_sources
    value=case('A');value['metadata'].pop('rfic60')
    value['excitations'][0]['power']={'value':1.,'unit':'W'}
    backend=SimpleNamespace(modal_two_port_source_state_spec=lambda _: {'accepted':False})
    with pytest.raises(ValueError,match='Explicit multimode'):
        apply_declared_sources(SimpleNamespace(solution_type='Modal'),value,backend,[])


def test_phase_guard_external_cancellation_cannot_late_complete_or_reset(tmp_path):
    start=datetime(2026,9,26,tzinfo=timezone.utc);clock=[start,0.]
    root=tmp_path/'run';root.with_name('run-watchdog').mkdir()
    guard=native.PhaseCancellation(SimpleNamespace(is_set=lambda:False),start+timedelta(seconds=3000),root,
        utcnow=lambda:clock[0],monotonic=lambda:clock[1])
    clock[:]=[start+timedelta(seconds=1800),1800.]
    assert guard.is_set();guard.observe_phase({'source':'native','phase':'native_start'})
    assert guard.phase=='admission';guard.finish()
    assert (tmp_path/'run-watchdog/modal-phase-receipt.json').is_file()


@pytest.mark.parametrize('phase,cutoff',[('native_start',2500),('native_exports',2800),('native_cleanup',3000)])
def test_phase_guard_blocked_native_deadlines(tmp_path,phase,cutoff):
    start=datetime(2026,9,26,tzinfo=timezone.utc);clock=[start,0.]
    root=tmp_path/'run';root.with_name('run-watchdog').mkdir()
    guard=native.PhaseCancellation(SimpleNamespace(is_set=lambda:False),start+timedelta(seconds=3000),root,
        utcnow=lambda:clock[0],monotonic=lambda:clock[1])
    for p in ['native_start','native_exports','native_cleanup']:
        guard.observe_phase({'source':'native','phase':p})
        if p==phase:break
    clock[:]=[start+timedelta(seconds=cutoff),float(cutoff)]
    assert guard.is_set()


@pytest.mark.parametrize('phase,duration',[('native_start',700),('native_exports',300)])
def test_relative_phase_limits_cannot_borrow_early_admission_time(tmp_path,phase,duration):
    start=datetime(2026,9,26,tzinfo=timezone.utc);clock=[start,0.]
    root=tmp_path/'run';root.with_name('run-watchdog').mkdir()
    guard=native.PhaseCancellation(SimpleNamespace(is_set=lambda:False),start+timedelta(seconds=3000),root,
        utcnow=lambda:clock[0],monotonic=lambda:clock[1])
    guard.observe_phase({'source':'native','phase':'native_start'})
    if phase=='native_exports':guard.observe_phase({'source':'native','phase':phase})
    clock[:]=[start+timedelta(seconds=duration-1),float(duration-1)]
    assert not guard.is_set()
    # Repeated progress cannot reset a phase clock.
    guard.observe_phase({'source':'native','phase':phase})
    clock[:]=[start+timedelta(seconds=duration),float(duration)]
    assert guard.is_set() and guard.failure['phase_elapsed_seconds']==duration


def test_complete_export_producer_codec_and_source_restoration(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native
    value=case('B');scene=model.fixture('B');app=source_app(scene,tmp_path/'project');q=model.quadrature_plan();n=5
    def export(hfss,roster,solution,freq,prefix,point_file,**kwargs):
        assert freq==model.FREQUENCY and solution=='modal60B : Modal60'
        assert np.array_equal(np.loadtxt(point_file,skiprows=1),q['points_m'])
        index=next(i for i,n in enumerate(scene['source_order']) if app.osolution.assignment[n][0]=='1W')
        e=np.full((320,3),index+1+2j);h=e*3
        path=Path(str(prefix)+'.fld');path.write_text('retained fake scalar fixture, never native evidence\n')
        return [str(path)],q['points_m'],e,h
    monkeypatch.setattr(hfss60_native,'_export_point_fields',export)
    data=SimpleNamespace(units_sweeps={'Freq':'GHz'},get_expression_data=lambda expression,**kwargs:([60.],[.1 if kwargs['formula']=='real' else -.01]))
    app.post=SimpleNamespace(get_solution_data=lambda **kwargs:data)
    def touchstone(**kwargs):
        assert kwargs['renormalization'] is False and kwargs['gamma_impedance_comments'] is False
        Path(kwargs['output_file']).write_text('! synthetic no-native producer control\n');return kwargs['output_file']
    app.export_touchstone=touchstone
    result=native.export_case(app,value,output_dir=tmp_path/'B',checkpoint=lambda:None,backend=None,byte_limit=2**20)
    assert result['simultaneous_source_field_coherence_tested'] is False
    assert yaml_io.read_yaml(tmp_path/'B/readback.yaml')['source_states']==result['source_states']
    with np.load(tmp_path/'B/modal-basis.npz',allow_pickle=False) as arrays:
        assert arrays['E_native_peak'].shape==(320,3,n)
        np.testing.assert_array_equal(arrays['canonical_incident_rms_sqrtW'],-np.eye(n))
        np.testing.assert_array_equal(arrays['H_rms'],arrays['H_native_peak']/math.sqrt(2))
    assert ports.source_readback(app,value,0)==result['restored_source']


def test_export_failure_restores_sources(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native
    value=case('A');app=source_app(model.fixture('A'),tmp_path/'project')
    def fail(*args,**kwargs):raise RuntimeError('retained deliberate exporter failure')
    monkeypatch.setattr(hfss60_native,'_export_point_fields',fail)
    with pytest.raises(RuntimeError,match='deliberate'):
        native.export_case(app,value,output_dir=tmp_path/'A',checkpoint=lambda:None,backend=None,byte_limit=2**20)
    assert yaml_io.read_yaml(tmp_path/'A/restored-source.yaml')==ports.source_readback(app,value,0)


def test_slot_binding_no_transfer_and_new_operation_is_unissued():
    start=datetime(2026,9,26,tzinfo=timezone.utc)
    a=native.controls_for_slot('A',start);b=native.controls_for_slot('B',start)
    assert a['budget']['deadline_utc']==b['budget']['issued_at_utc']
    assert (datetime.fromisoformat(b['budget']['deadline_utc'])-start).total_seconds()==6000
    b['budget']['issued_at_utc']=a['budget']['issued_at_utc']
    with pytest.raises(ValueError):native.validate_controls(b)
    assert native.revised_proposal()['native_authorized'] is False


def test_actual_entrypoint_dispatches_existing_owned_host_with_external_cancellation(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native,hfss60_watchdog
    from metaclaw_hfss.runtime import design_host
    value=request();source=value['metadata']['canonical_design']['request']
    source['execution']=native.controls_for_slot('A',datetime.now(timezone.utc))
    value=native.build_request('A',created_at=source['lowering_options']['created_at'],controls=source['execution'],resource_policy=source['resource_policy'])
    class Watchdog:
        def __init__(self,root,*args):self.directory=Path(str(root)+'-watchdog')
        def __enter__(self):self.directory.mkdir();return self
        def __exit__(self,*args):pass
        def is_set(self):return False
    observed=[]
    def launch(simir,root,**kwargs):
        assert simir==value and kwargs['allow_launch'] is True
        guard=kwargs['cancellation'];assert isinstance(guard,native.PhaseCancellation)
        assert not guard.is_set();kwargs['progress']({'source':'native','phase':'native_start','detail':'synthetic admission'})
        assert guard.phase=='analysis';observed.append(root)
        return {'success':True,'solver_execution_verified':False,'synthetic_no_native':True}
    monkeypatch.setattr(hfss60_watchdog,'OwnedWatchdog',Watchdog);monkeypatch.setattr(design_host,'launch',launch)
    result=hfss60_native.run(value,tmp_path/'owned',allow_launch=True,runtime_descriptor={'test':'not consumed'})
    assert result['synthetic_no_native'] and observed==[tmp_path/'owned']
    assert (tmp_path/'owned-watchdog/modal-phase-receipt.json').is_file()


def test_worker_snapshot_has_complete_pure_native_calibration_closure(tmp_path):
    import subprocess,sys
    from metaclaw_solvers.rfic_inverse import hfss60_native
    from metaclaw_hfss.runtime.design_campaign import bound_simulation_support
    for name,source in {**bound_simulation_support(),**hfss60_native.bound_support()}.items():
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(source.read_bytes())
    yaml_io.write_yaml(tmp_path/'input.yaml',request())
    script='''from pathlib import Path
import sys
root=Path(sys.argv[1]).resolve();sys.path.insert(0,str(root/'hfss'))
from metaclaw_core import yaml_io
from metaclaw_core.aedt_edit import modal_sources
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from simulation.adapters.hfss_construction.canonical_design import require_rfic60_hooks
value=yaml_io.read_yaml(root/'input.yaml')
native.validate_input(value,require_native=True,reconstruct=False)
require_rfic60_hooks(native.family_hooks())
assert native.bind_sources(value,['L:1','Wave Port','L:2','Wave Port','R:1','Wave Port','R:2','Wave Port'])['native_source_order']==['L:1','L:2','R:1','R:2']
assert 'simulation.simir' not in sys.modules and 'ansys.aedt.core' not in sys.modules
assert callable(modal_sources.capture_saved_blocks)
for name,module in list(sys.modules.items()):
 if name.split('.')[0] in ('simulation','metaclaw_solvers','metaclaw_core'):
  assert Path(module.__file__).resolve().is_relative_to(root),name
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',script,str(tmp_path)],cwd=tmp_path,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr


def test_frozen_integrated_packet_is_unissued(tmp_path):
    import os
    destination=Path(os.environ['MODAL_PACKET_DIR']).with_name('integrated-packet') if 'MODAL_PACKET_DIR' in os.environ else tmp_path/'packet'
    native.freeze_packet(destination)
    proposal=yaml_io.read_yaml(destination/'revised-two-admission-proposal.yaml')
    assert proposal['native_authorized'] is False and proposal['aggregate_seconds']==6000
    for design in ('A','B'):
        value=yaml_io.read_yaml(destination/('UNISSUED-request-'+design+'.yaml'))
        native.validate_input(value)
        assert value['metadata']['canonical_design']['request']['execution']['aggregate_operation']['case']==design


@pytest.mark.parametrize('design',['A','B'])
def test_translated_calibration_runner_remains_fixed_single_design_owner(tmp_path,design):
    from metaclaw_solvers.rfic_inverse import hfss60_native
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    source=request()['metadata']['canonical_design']['request']
    start=datetime(2000,1,1,tzinfo=timezone.utc)
    value=native.build_request(design,created_at=start.isoformat(),controls=native.controls_for_slot(design,start),resource_policy=source['resource_policy'])
    translated=HfssPyaedtAdapter().translate(value,tmp_path/'translation',runner_renderer=hfss60_native.render_runner)
    assert translated.success
    script=(tmp_path/'translation/run_hfss.py').read_text(encoding='utf-8')
    namespace={'__name__':'test_generated_native_not_executed','__file__':str(tmp_path/'translation/run_hfss.py')}
    exec(compile(script,namespace['__file__'],'exec'),namespace)
    assert callable(namespace['rfic60_canonical_dispatch'])
    # No request-selected runner; ownership/release still belongs to the exact
    # canonical dispatch used by prior one-project/one-setup native cases.
    assert 'module.dispatch(args, **kwargs)' in script


def test_reopened_independent_mode_line_must_match(tmp_path):
    value=case('A');app=source_app(model.fixture('A'),tmp_path/'project')
    app.boundaries=[SimpleNamespace(name=side,props=model.expected_wave_properties(side)) for side in ('L','R')]
    app.oboundary.GetBoundaryAssignment=lambda side:[1 if side=='L' else 2]
    app.modeler={'wave_L':SimpleNamespace(id=1,faces=[SimpleNamespace(id=11)]),
                 'wave_R':SimpleNamespace(id=2,faces=[SimpleNamespace(id=12)])}
    assert native.read_ports(app,value)['verified'] is True
    app.boundaries[0].props['Modes']['Mode2']['IntLine']['Start'][1]='1.5mm'
    with pytest.raises(ValueError,match='mode lines'):native.read_ports(app,value)


def test_aggregate_wrapper_ordinary_admissions_are_separate_no_slot_transfer(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native
    start=datetime(2026,9,26,tzinfo=timezone.utc);clock=[start,0.];calls=[]
    class Clock:
        @staticmethod
        def now(tz):return clock[0]
    def sleep(dt):clock[0]+=timedelta(seconds=dt);clock[1]+=dt
    def run(value,root,**kwargs):
        source=value['metadata']['canonical_design']['request'];design=source['scene']['design']
        assert kwargs['allow_launch'] is True and root.name=='case-'+design
        assert clock[0]>=datetime.fromisoformat(source['execution']['budget']['issued_at_utc'])
        calls.append((design,root,source['execution']['budget']))
        sleep(2000.)
        return {'success':True,'synthetic_no_native':True}
    monkeypatch.setattr(native,'datetime',Clock);monkeypatch.setattr(native.time,'sleep',sleep)
    monkeypatch.setattr(native.time,'monotonic',lambda:clock[1]);monkeypatch.setattr(hfss60_native,'run',run)
    # Keep real datetime parser for contract construction; only issuance observes
    # the injected clock through a subclass, never request-supplied code.
    class Clock(datetime):
        @classmethod
        def now(cls,tz):return clock[0]
    monkeypatch.setattr(native,'datetime',Clock)
    result=native.run_campaign(tmp_path/'aggregate',runtime_descriptor={'synthetic':True},authorized=True)
    assert len(result)==2 and [r[0] for r in calls]==['A','B']
    assert calls[0][2]['deadline_utc']==calls[1][2]['issued_at_utc']
    assert clock[0]==start+timedelta(seconds=5000)
    receipt=yaml_io.read_yaml(tmp_path/'aggregate/aggregate-receipt.yaml')
    assert receipt['operational_completion'] is True and receipt['scientific_validation_verified'] is False


@pytest.mark.parametrize('missing',['E','H'])
def test_incomplete_driven_column_is_not_hidden_by_nonzero_neighbors(missing):
    scene=model.fixture('A');q=model.quadrature_plan();e=np.ones((320,3,4),complex);h=e.copy()
    (e if missing=='E' else h)[:,:,2]=0
    states=[{'source_id':name,'before':{k:list(v) for k,v in model.source_assignments(scene,i).items()},
             'after':{k:list(v) for k,v in model.source_assignments(scene,i).items()}}
            for i,name in enumerate(scene['source_order'])]
    with pytest.raises(ValueError,match='Every driven column'):
        model.validate_field_bank(scene,points_m=q['points_m'],electric_peak=e,magnetic_peak=h,
            metadata=model.field_bank_metadata(scene),source_states=states)


def test_raw_diagnostic_captures_all_getters_before_mode_count_refusal(tmp_path):
    value=case('A');app=source_app(model.fixture('A'),tmp_path);calls=[]
    original=app.osolution.GetAllSources
    def names():calls.append('names');return original()
    def modes():calls.append('modes');return ['9']*4
    def magnitudes():calls.append('magnitudes');return ['0W','0W']
    def phases():calls.append('phases');return ['0deg','0deg']
    app.osolution.GetAllSources=names;app.osolution.GetAllSourceModes=modes
    app.osolution.GetAllSourceMagnitudes=magnitudes;app.osolution.GetAllSourcePhases=phases
    with pytest.raises(ValueError,match='counts') as raised:ports.source_readback(app,value,0)
    assert calls==['names','modes','magnitudes','phases']
    raw=raised.value.native_source_diagnostic['observation']['getters']
    assert raw['names']==['R','L'] and raw['modes']==['9','9','9','9']
    assert raw['magnitudes']==['0W','0W'] and raw['phases']==['0deg','0deg']
