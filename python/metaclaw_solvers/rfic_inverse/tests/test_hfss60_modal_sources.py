"""Saved native ID/index binding and complete diagnostics; no native calls."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core.aedt_edit import modal_sources as saved
from metaclaw_solvers.rfic_inverse import hfss60_modal_calibration as model,hfss60_modal_results as reader
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_modal_native import case,source_app
from simulation.adapters.hfss_construction import modal_calibration_ports as ports


def test_actual_modal03_shape_fails_original_pair_assumption_then_passes_saved_binding(tmp_path):
    app=source_app(model.fixture('A'),tmp_path);app.osolution.GetAllSources=lambda:['L','R']
    app.osolution.GetAllSourceModes=lambda:['2','2']
    with pytest.raises(ValueError,match='Incomplete source-mode readback'):
        names=list(app.osolution.GetAllSources());modes=list(app.osolution.GetAllSourceModes())
        ports.require(len(names)==len(modes)==4,'Incomplete source-mode readback')
    state=ports.set_sources(app,case('A'),0)
    assert state['validation']['parallel_quantity_array_order_assumed'] is False
    assert state['validation']['keyed_scaling_index_conventions_consistent_with_saved_state']==['zero_based']
    assert state['raw_names']==['L','R'] and state['raw_modes']==['2','2']
    assert len(state['raw_magnitudes'])==2
    assert len(state['validation']['saved_state']['entries'])==4
    assert reader.require_source_state(model.fixture('A'),state,0)


@pytest.mark.parametrize('design',['A','B'])
def test_every_keyed_saved_basis_and_restore_replays_without_flattening(design,tmp_path):
    scene=model.fixture(design);app=source_app(scene,tmp_path);states=[]
    for i,name in enumerate(scene['source_order']):
        before=ports.set_sources(app,case(design),i);after=ports.source_readback(app,case(design),i)
        assert before==after
        states.append({'id':name,'before':before,'after':after})
    restored=ports.set_sources(app,case(design),0)
    assert reader.require_sources(scene,states,restored)


def test_one_based_getter_is_reported_from_saved_entries_not_assumed(tmp_path):
    scene=model.fixture('A');app=source_app(scene,tmp_path)
    original=app.osolution.GetExcitationScaling
    app.osolution.GetExcitationScaling=lambda name,index:original(name,index-1)
    state=ports.set_sources(app,case('A'),0)
    assert state['validation']['keyed_scaling_index_conventions_consistent_with_saved_state']==['one_based']
    assert state['validation']['keyed_scaling_index_convention_established']


def test_unknown_scaling_grammar_retained_but_never_invented_as_power(tmp_path):
    app=source_app(model.fixture('A'),tmp_path)
    app.osolution.GetExcitationScaling=lambda *args:['Unknown=1']
    state=ports.set_sources(app,case('A'),0)
    assert state['validation']['keyed_scaling_index_conventions_consistent_with_saved_state']==[]
    assert not state['validation']['keyed_scaling_index_convention_established']
    assert reader.require_source_state(model.fixture('A'),state,0)


def test_recognized_keyed_scaling_cannot_contradict_saved_source(tmp_path):
    app=source_app(model.fixture('A'),tmp_path)
    app.osolution.GetExcitationScaling=lambda *args:['Magnitude=3W','Phase=0deg']
    with pytest.raises(ValueError,match='contradicts') as exc:ports.set_sources(app,case('A'),0)
    assert exc.value.native_source_diagnostic['checkpoint']['saved']


def test_native_checkpoint_size_admitted_before_read_bytes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    app=source_app(model.fixture('A'),tmp_path);target=Path(app.project_file)
    original_stat=Path.stat;original_read=Path.read_bytes
    def stat(path,*args,**kwargs):
        actual=original_stat(path,*args,**kwargs)
        return SimpleNamespace(st_mode=actual.st_mode,st_size=16*2**20+1) if path==target else actual
    def read(path):
        if path==target:raise AssertionError('Oversized native checkpoint must not be read')
        return original_read(path)
    monkeypatch.setattr(Path,'stat',stat);monkeypatch.setattr(Path,'read_bytes',read)
    with pytest.raises(ValueError,match='16MiB'):ports.set_sources(app,case('A'),0)


@pytest.mark.parametrize('change',[
    lambda b:b.update(solutions_block=b['solutions_block'].replace("Magnitude='1W'","Magnitude='0W'")),
    lambda b:b.update(solutions_block=b['solutions_block'].replace('Index=1','Index=0')),
    lambda b:b.update(solutions_block=b['solutions_block'].replace('ID=7','ID=999')),
    lambda b:b.update(solutions_block=b['solutions_block'].replace('IncludePortPostProcessing=false','IncludePortPostProcessing=true')),
    lambda b:b.update(solutions_block=b['solutions_block'].replace("Phase='0deg'","Phase='nan'")),
    lambda b:b.update(boundaries_block=b['boundaries_block'].replace('NumModes=2','NumModes=1')),
    lambda b:b.update(boundaries_block=b['boundaries_block'].replace('ID=7','ID=6')),
    lambda b:b.update(native_design_name_literal="'other'"),
])
def test_original_saved_source_blocks_are_replayed_not_derived_flags(change,tmp_path):
    scene=model.fixture('A');state=ports.set_sources(source_app(scene,tmp_path),case('A'),0)
    change(state['observation']['saved_blocks'])
    with pytest.raises((ValueError,RuntimeError)):reader.require_source_state(scene,state,0)


def test_all_getters_and_owned_checkpoint_survive_early_registry_refusal(tmp_path):
    app=source_app(model.fixture('A'),tmp_path);called=[]
    for key in ('GetAllSources','GetAllSourceModes','GetAllSourceMagnitudes','GetAllSourcePhases','GetIncludePortPostProcessing','GetExcitationScaling'):
        original=getattr(app.osolution,key)
        def call(*args,key=key,original=original):called.append(key);return original(*args)
        setattr(app.osolution,key,call)
    app.oboundary.GetExcitations=lambda:['L:1','Wave Port']
    with pytest.raises(ValueError,match='registry') as exc:ports.set_sources(app,case('A'),0)
    diagnostic=exc.value.native_source_diagnostic
    assert diagnostic['checkpoint']['saved'] and Path(app.project_file).is_file()
    assert len(diagnostic['observation']['keyed_scaling'])==2
    assert set(called)=={'GetAllSources','GetAllSourceModes','GetAllSourceMagnitudes','GetAllSourcePhases','GetIncludePortPostProcessing','GetExcitationScaling'}
    assert diagnostic['observation']['getters']['magnitudes'] is not None


def test_getter_exception_does_not_hide_other_raw_getters_or_checkpoint(tmp_path):
    app=source_app(model.fixture('A'),tmp_path)
    def fail():raise RuntimeError('actual getter failed')
    app.osolution.GetAllSourceModes=fail
    with pytest.raises(ValueError,match='getter failed') as exc:ports.set_sources(app,case('A'),0)
    raw=exc.value.native_source_diagnostic
    assert raw['observation']['getters']['errors']['modes']['message']=='actual getter failed'
    assert raw['observation']['getters']['phases'] and raw['checkpoint']['saved']


def test_actual_workflow_retains_original_failure_and_saved_checkpoint(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from simulation.adapters.hfss_construction import workflow,materials,geometry,boundaries,setups,ports as dispatch,planar_bridge,current_sources
    app=source_app(model.fixture('A'),tmp_path);app.modeler=SimpleNamespace(object_names=[])
    app.oboundary.GetExcitations=lambda:['L:1','Wave Port']
    monkeypatch.setattr(workflow,'plan_design',lambda value:{'intent':{}})
    monkeypatch.setattr(workflow,'set_native_length_unit',lambda *args:{})
    monkeypatch.setattr(planar_bridge,'prepare_nodes',lambda *args,**kwargs:{})
    monkeypatch.setattr(current_sources,'configure_solution_mode',lambda *args:None)
    for module in (materials,geometry,boundaries):monkeypatch.setattr(module,'apply',lambda *args:{})
    monkeypatch.setattr(dispatch,'apply',lambda h,s,b,c:{'state':ports.set_sources(h,s,0,project_path=c['output_path'])})
    def forbidden(*args):raise AssertionError('No setup or solve after refused source')
    monkeypatch.setattr(setups,'apply',forbidden)
    backend=SimpleNamespace(HFSS_LENGTH_UNITS={'mm'},hfss_project_solution_type=lambda x:'Modal',
        create_design_parameters=lambda *args:{},json_safe=lambda x:x,geometry_lowering_errors=lambda *args,**kwargs:[])
    for name in ('setup_frequency_errors','parameter_contract_errors','frequency_sweep_errors','setup_sweep_reference_errors',
                 'port_excitation_errors','transform_errors','boolean_relation_errors','mesh_refinement_errors',
                 'material_definition_errors','material_reference_errors','source_boundary_lowering_errors'):
        setattr(backend,name,lambda *args:[])
    with pytest.raises(workflow.BuildFailure) as exc:workflow.build_one(app,case('A'),tmp_path,tmp_path/'owned.aedt',backend=backend)
    retained=exc.value.report['native_source_diagnostic']
    assert retained['checkpoint']['saved'] and (tmp_path/'owned.aedt').is_file()
    assert retained['observation']['getters']['magnitudes']
    assert exc.value.report['accepted'] is False and exc.value.report['solve_requested'] is False


def test_each_native_source_read_really_saves_current_state(tmp_path):
    app=source_app(model.fixture('A'),tmp_path)
    first=ports.set_sources(app,case('A'),0)
    second=ports.set_sources(app,case('A'),1)
    assert len(app.save_calls)==2
    assert first['observation']['saved_blocks']['solutions_block']!=second['observation']['saved_blocks']['solutions_block']
    # A nominal True save return cannot conceal a stale checkpoint.
    app.save_project=lambda *args:True
    with pytest.raises(ValueError,match='state differs'):ports.set_sources(app,case('A'),0)
