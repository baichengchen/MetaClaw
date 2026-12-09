"""Source-only native-shaped caller tests; no AEDT or simulated material truth."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from simulation.test_hfss_pcb_line import NativeFixture,NATIVE_MATERIALS
from simulation.adapters.hfss_construction import pcb_line_contract as pcb
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical
from simulation.adapters.hfss_construction import pcb_line_readback as readback,pcb_line_lowering as lowering
from simulation.adapters.hfss_construction.backend import load_backend


def getters(native,*,raw=None,primary=None,debug_error=False):
    calls=[]
    def get(name):
        calls.append(name)
        if primary is not None:raise primary
        return raw if raw is not None else native.material_data[name]
    def roster():
        calls.append('ROSTER')
        if debug_error and calls.count('ROSTER')>1:raise LookupError('optional roster unavailable')
        return list(native.material_data)
    manager=SimpleNamespace(GetData=get)
    definition=SimpleNamespace(GetManager=lambda name:manager,GetProjectMaterialNames=roster)
    native.oproject=SimpleNamespace(GetDefinitionManager=lambda:definition,GetName=lambda:'SourceFixtureProject')
    native.odesign.GetName=lambda:'SourceFixtureDesign'
    return calls


def test_success_preserves_exact_tokens_types_and_required_project_roster():
    n=NativeFixture();calls=getters(n)
    result=readback.observe(n,n.source,material_bindings=n.material_bindings())
    assert result['verified']and not result['physical_qualified']
    assert calls==['ROSTER',*NATIVE_MATERIALS.values()]
    for key,record in result['materials'].items():
        assert record['raw_GetData']==n.material_data[NATIVE_MATERIALS[key]]
        assert record['raw_capture']['available']and record['raw_capture']['lossless_native_tokens']


@pytest.mark.parametrize('raw',[[],['NAME:wrong'],['NAME:'+NATIVE_MATERIALS['copper'].upper()]])
def test_exact_identity_still_refuses_and_raw_is_retained_when_debug_getter_fails(raw):
    n=NativeFixture();calls=getters(n,raw=raw,debug_error=True)
    with pytest.raises(RuntimeError,match='Native constitutive material identity differs')as caught:readback.observe(n,n.source,material_bindings=n.material_bindings())
    d=caught.value.native_material_diagnostic
    assert d['attempts'][0]['raw_capture']['value']==raw
    assert d['attempts'][0]['exact_GetData_argument']==NATIVE_MATERIALS['copper']
    assert not d['project_material_names']['available']and d['primary_error_type']=='builtins.RuntimeError'
    assert calls==['ROSTER',NATIVE_MATERIALS['copper'],'ROSTER']and d['accepted']is False


def test_GetData_primary_exception_identity_survives_all_optional_getter_failures():
    n=NativeFixture();primary=LookupError('PRIMARY');getters(n,primary=primary,debug_error=True)
    n.oproject.GetName=lambda:(_ for _ in()).throw(RuntimeError('project getter'))
    n.odesign.GetName=lambda:(_ for _ in()).throw(RuntimeError('design getter'))
    with pytest.raises(LookupError)as caught:readback.observe(n,n.source,material_bindings=n.material_bindings())
    assert caught.value is primary
    d=primary.native_material_diagnostic
    assert d['attempts'][0]['getter_completed']is False
    assert all(d[key]['available']is False for key in ['project_material_names','project_name','design_name'])


def test_builtin_container_traversal_ignores_overridden_native_iterators():
    class Block(list):
        def __iter__(self):raise AssertionError('override iteration invoked')
        def __getitem__(self,key):raise AssertionError('override indexing invoked')
        def __len__(self):raise AssertionError('override length invoked')
    n=NativeFixture();calls=[]
    original=n.material_data
    for name,value in original.items():original[name]=Block(value)
    getters(n)
    result=readback.observe(n,n.source,material_bindings=n.material_bindings())
    assert result['verified']
    assert result['materials']['copper']['raw_capture']['returned_type'].endswith('.Block')


def test_opaque_native_handle_getattribute_iter_repr_are_never_touched():
    class Handle:
        def __getattribute__(self,name):raise AssertionError('native attribute invoked')
        def __iter__(self):raise AssertionError('native iterator invoked')
        def __repr__(self):raise AssertionError('native repr invoked')
    capture=readback.capture_plain([Handle()])
    assert capture['available']is False and capture['reason']=='opaque native value'


def bad_tree(kind):
    if kind=='opaque':return object()
    if kind=='nonfinite':return float('nan')
    if kind=='oversize':return 'X'*70000
    if kind=='cycle':
        a=[];a.append(a);return a
    a=[]
    for _ in range(18):a=[a]
    return a


@pytest.mark.parametrize('kind',['opaque','nonfinite','oversize','cycle','depth'])
def test_unavailable_raw_capture_never_becomes_native_acceptance(kind):
    n=NativeFixture();raw=list(n.material_data[NATIVE_MATERIALS['copper']])+['extra:=',bad_tree(kind)]
    getters(n,raw=raw,debug_error=True)
    with pytest.raises(ValueError,match='capture unavailable')as caught:readback.observe(n,n.source,material_bindings=n.material_bindings())
    capture=caught.value.native_material_diagnostic['attempts'][0]['raw_capture']
    assert capture['available']is False and capture['raw_value_omitted']and not capture['lossless_native_tokens']
    assert 'value'not in capture


def test_later_scalar_and_geometry_refusals_keep_the_same_raw_evidence():
    n=NativeFixture();n.material_data[NATIVE_MATERIALS['copper']][6]='nanS/m';getters(n)
    with pytest.raises((ValueError,RuntimeError))as caught:readback.observe(n,n.source,material_bindings=n.material_bindings())
    assert caught.value.native_material_diagnostic['attempts'][0]['raw_capture']['value'][6]=='nanS/m'
    n=NativeFixture();n.mat['signal']='PEC';getters(n)
    with pytest.raises(ValueError)as caught:readback.observe(n,n.source,material_bindings=n.material_bindings())
    assert len(caught.value.native_material_diagnostic['attempts'])==3


def fixture_lowering(monkeypatch,*,fail_header=True):
    from simulation.adapters.hfss_construction import materials,geometry,boundaries
    n=NativeFixture('ports_coarse')
    class Modeler(dict):pass
    n.modeler=Modeler({key:SimpleNamespace(solve_inside=True)for key in ('signal','ground')})
    n.modeler.oeditor=n;n.modeler.object_names=list(n.ids)
    def material_apply(app,source,backend,context):
        context.update(app.material_context())
        return {'material_definitions':deepcopy(context['material_readbacks'])}
    monkeypatch.setattr(materials,'apply',material_apply)
    def geometry_apply(app,source,backend,context):
        context['objects'].update({key:object()for key in n.ids});n.modeler.object_names=list(n.ids)
        return {'source_fixture_geometry':list(n.ids)}
    monkeypatch.setattr(geometry,'apply',geometry_apply)
    monkeypatch.setattr(boundaries,'apply',lambda *a,**kw:{'source_fixture_boundaries':True})
    setup=SimpleNamespace(name='pcb_line',props={},auto_update=True,update=lambda:True)
    n.create_setup=lambda **kw:setup;n.wave_port=lambda **kw:SimpleNamespace(name=kw['name'])
    n.analyze_setup=lambda *a,**kw:pytest.fail('Analyze reached');n.save_project=lambda *a:pytest.fail('Save reached')
    if fail_header:n.material_data[NATIVE_MATERIALS['copper']][0]='NAME:CAPTURE_THIS_EXACT_TOKEN'
    getters(n,debug_error=True)
    context=dict(length_unit='mm',objects={},phase=lambda name:nullcontext())
    return n,context


@pytest.mark.parametrize('fail_header',[False,True])
def test_same_lowering_caller_retains_completed_material_ports_setup_on_refusal(monkeypatch,fail_header):
    n,context=fixture_lowering(monkeypatch,fail_header=fail_header)
    if not fail_header:
        assert lowering.apply(n,n.source,load_backend(),context)['native_source_geometry']['verified'];return
    with pytest.raises(RuntimeError,match='identity differs')as caught:lowering.apply(n,n.source,load_backend(),context)
    d=caught.value.native_material_diagnostic;partial=d['pcb_line_construction_partial']
    assert partial['available']and partial['value']['accepted']is False
    records=partial['value']['component_records']
    assert len(records['ports']['port_excitations'])==2
    assert records['setup_setter_steps'][-1]['state']=='returned_true'
    assert records['diagnostic_steps'][-1]=={'step':'native_source_observation','state':'started',
        'scope':'source-order/setter return; independent native verification is separate'}
    assert partial['value']['material_readbacks']['copper']['native_name']=='copper'
    assert d['attempts'][0]['raw_capture']['value'][0]=='NAME:CAPTURE_THIS_EXACT_TOKEN'
    json.dumps(d,allow_nan=False)


def test_existing_workflow_BuildFailure_persists_same_diagnostic_without_shared_edit(monkeypatch,tmp_path):
    from simulation.adapters.hfss_construction import workflow
    n,context=fixture_lowering(monkeypatch)
    n.modeler.object_names=[]
    monkeypatch.setattr(workflow,'set_native_length_unit',lambda *a:{'fixture_only':True})
    backend=SimpleNamespace(HFSS_LENGTH_UNITS={'mm'},hfss_project_solution_type=lambda source:'Modal',
        create_design_parameters=lambda *a:{},material_definition_spec=load_backend().material_definition_spec,json_safe=lambda value:value,geometry_lowering_errors=lambda *a,**kw:[],
        assignment_names=lambda value:[])
    for name in ('setup_frequency_errors','parameter_contract_errors','frequency_sweep_errors','setup_sweep_reference_errors',
        'port_excitation_errors','transform_errors','boolean_relation_errors','mesh_refinement_errors',
        'material_definition_errors','material_reference_errors','source_boundary_lowering_errors'):
        setattr(backend,name,lambda source:[])
    with pytest.raises(workflow.BuildFailure)as caught:
        workflow.build_one(n,canonical.bind('ports_coarse'),tmp_path,tmp_path/'unsaved.aedt',backend=backend)
    diagnostic=caught.value.report['native_material_diagnostic']
    assert diagnostic['attempts'][0]['raw_capture']['value'][0]=='NAME:CAPTURE_THIS_EXACT_TOKEN'
    assert diagnostic['pcb_line_construction_partial']['value']['component_records']['setups']['ports_only']
    assert not caught.value.report['accepted']and not(tmp_path/'unsaved.aedt').exists()


def test_unavailable_component_cannot_erase_other_completed_binding_and_setter_fields(monkeypatch):
    from simulation.adapters.hfss_construction import geometry
    n,context=fixture_lowering(monkeypatch)
    monkeypatch.setattr(geometry,'apply',lambda *a,**kw:{'opaque_component':object()})
    with pytest.raises(RuntimeError)as caught:lowering.apply(n,n.source,load_backend(),context)
    diagnostic=caught.value.native_material_diagnostic
    assert diagnostic['pcb_line_construction_partial']['available']is False
    fields=diagnostic['pcb_line_partial_fields']
    assert all(field['available']for field in fields.values())
    assert len(fields['ports']['value']['port_excitations'])==2
    assert fields['setup']['value']['setter_steps'][-1]['state']=='returned_true'
    assert fields['material_readbacks']['value']['copper']['native_name']=='copper'
