"""Material identity regressions at actual PCB callers; native-shaped data only."""
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from copy import deepcopy
import pytest
from simulation.test_hfss_pcb_line import NativeFixture,native_text
from simulation.test_hfss_pcb3d import fixture as v2fixture,saved as v2saved
from simulation.adapters.hfss_construction import pcb_line_contract as v1,pcb_line_v2 as v2
from simulation.adapters.hfss_construction.backend import load_backend

# Exact failed native06 observation: display query returned an empty list;
# creation had already bound the source IDs to these exact native definitions.
# Full private report remains in the retained experiment; no native API runs here.
RAW={'attempts':[{'exact_GetData_argument':'PCB_Copper_58MSm','raw_capture':{'value':[]}}],
     'project_material_names':{'value':['vacuum','copper','substrate','air']}}
from simulation.adapters.hfss_construction import pcb_line_readback as readback,pcb_line_lowering as lowering,pcb_line_canonical as canonical

def context():
    return NativeFixture().material_context()

def native(case='ports_coarse',version=1):
    n=NativeFixture(case)if version==1 else v2fixture(case)
    n.mat={body:('copper'if body in('signal','ground')else body)for body in n.bounds}
    n.calls=[];n.project_names=deepcopy(RAW['project_material_names']['value'])
    def get(name):n.calls.append(name);return deepcopy(n.material_data.get(name,[]))
    definition=SimpleNamespace(GetManager=lambda kind:SimpleNamespace(GetData=get),
        GetProjectMaterialNames=lambda:list(n.project_names))
    n.oproject=SimpleNamespace(GetDefinitionManager=lambda:definition,GetName=lambda:'CanonicalDesign')
    n.odesign.GetName=lambda:'HFSSDesign1'
    bindings=readback.construction_material_bindings(n.source,load_backend(),context())
    return n,bindings

def observe(n,bindings,version=1):
    return readback.observe(n,n.source,material_bindings=bindings,**({'source_contract':v2}if version==2 else {}))

def saved_bytes(n,version):
    return native_text(n)if version==1 else v2saved(n)


def test_actual_captured_refusal_reproduces_then_correct_exact_raw_succeeds():
    n,b=native();assert RAW['attempts'][0]['exact_GetData_argument']=='PCB_Copper_58MSm'
    assert RAW['attempts'][0]['raw_capture']['value']==[]
    manager=n.oproject.GetDefinitionManager().GetManager('Material')
    assert manager.GetData('PCB_Copper_58MSm')==[]
    assert n.calls==['PCB_Copper_58MSm']
    n.calls.clear();r=observe(n,b)
    assert n.calls==['copper','substrate','air']and r['verified']and not r['physical_qualified']
    assert r['materials']['copper']['raw_GetData']==n.material_data['copper']

@pytest.mark.parametrize('version,case',[(1,c)for c in v1.CASES]+[(2,c)for c in v2.CASES])
def test_every_closed_source_uses_real_backend_requested_and_exact_native_names(version,case):
    n,b=native(case,version);r=observe(n,b,version)
    assert all(row['requested_native_name']==key and row['native_name']==key for key,row in r['materials'].items())
    assert n.source['materials'][0]['name']==v1.MATERIALS[n.source['materials'][0]['id']]
    assert r['verified']and not r['physical_qualified']

@pytest.mark.parametrize('token',['.02S/m','.020000S/m','2e-2S/m'])
def test_equivalent_conductivity_uses_existing_quantity_policy(token):
    n,b=native();raw=n.material_data['substrate'];raw[raw.index('conductivity:=')+1]=token
    assert observe(n,b)['verified']

@pytest.mark.parametrize('token',['.0201S/m','0S/m','nanS/m','1e-999S/m','0.02W','20mS/m'])
def test_property_changes_nonfinite_underflow_units_still_refuse(token):
    n,b=native();raw=n.material_data['substrate'];raw[raw.index('conductivity:=')+1]=token
    with pytest.raises((ValueError,RuntimeError)):observe(n,b)

@pytest.mark.parametrize('change',['header','assignment','roster_missing','roster_ambiguous','source','requested','resolved','binding','absent'])
def test_identity_source_and_scope_changes_refuse_without_alias_fallback(change):
    n,b=native()
    if change=='header':n.material_data['copper'][0]='NAME:COPPER'
    elif change=='assignment':n.mat['signal']=v1.MATERIALS['copper']
    elif change=='roster_missing':n.project_names.remove('copper')
    elif change=='roster_ambiguous':n.project_names.append('Copper')
    elif change=='source':b['copper']['source_material']['name']='foreign'
    elif change=='requested':b['copper']['requested_native_name']='foreign'
    elif change=='resolved':b['copper']['native_name']='Copper'
    elif change=='binding':b['copper']['native_name_binding']['verified']=False
    elif change=='absent':b=None
    with pytest.raises((ValueError,RuntimeError)):observe(n,b)

@pytest.mark.parametrize('version,case',[(1,'ports_coarse'),(2,'a2_e8_ports_coarse'),(2,'a2_e8_mesh0')])
def test_saved_then_actual_fresh_reopen_caller_uses_same_bound_identity(tmp_path,version,case):
    n,b=native(case,version);path=tmp_path/'CanonicalDesign.aedt'
    n.save_project=lambda value:(Path(value).write_bytes(native_text(n)if version==1 else v2saved(n))or True)
    # Return must be literal True, as in the unchanged native save gate.
    def save(value):Path(value).write_bytes(saved_bytes(n,version));return True
    n.save_project=save
    kwargs={'source_contract':v2}if version==2 else {}
    before=lowering.save_and_verify(n,n.source,path,phase='saved_before_reopen',material_bindings=b,**kwargs)
    built={'pcb_line_saved':before,'pcb_line_construction':{'native_source_geometry':{'material_bindings':b}}}
    fresh,unused=native(case,version);fresh.save_project=lambda *a:pytest.fail('Fresh reopen must not save')
    simir=canonical.bind(case)if version==1 else canonical.bind_v2(case)
    result=canonical.verify_reopened(fresh,simir,path,built)
    assert result['verified']and result['phase']=='fresh_reopen_before_analyze'and fresh.calls==['copper','substrate','air']
    fresh.mat['ground']='pec'
    with pytest.raises(ValueError):canonical.verify_reopened(fresh,simir,path,built,phase='fresh_reopen_after_analyze')
    fresh.mat['ground']='copper';fresh.material_data['substrate'][0]='NAME:foreign'
    with pytest.raises(RuntimeError):canonical.verify_reopened(fresh,simir,path,built)

def test_actual_lowering_constructs_binding_after_completed_generic_definition(monkeypatch):
    from simulation.adapters.hfss_construction import materials,geometry,boundaries
    n,b=native();ctx=context();ctx.update(length_unit='mm',objects={},phase=lambda name:nullcontext())
    class Modeler(dict):pass
    n.modeler=Modeler({body:SimpleNamespace(solve_inside=True)for body in('signal','ground')})
    n.modeler.oeditor=n;n.modeler.object_names=list(n.ids)
    monkeypatch.setattr(materials,'apply',lambda *a,**k:{'material_definitions':ctx['material_readbacks']})
    monkeypatch.setattr(geometry,'apply',lambda *a,**k:{'fixture_geometry':True})
    monkeypatch.setattr(boundaries,'apply',lambda *a,**k:{'fixture_boundaries':True})
    setup=SimpleNamespace(name='pcb_line',auto_update=True,props={},update=lambda:True)
    n.create_setup=lambda **k:setup;n.wave_port=lambda **k:SimpleNamespace(name=k['name'])
    n.analyze_setup=lambda *a:pytest.fail('No Analyze permitted')
    result=lowering.apply(n,n.source,load_backend(),ctx)
    assert result['native_source_geometry']['material_bindings']==b
    assert not result['solve_performed']and setup.props['PortMinTri']==1000


@pytest.mark.parametrize('version,fail',[(1,False),(1,True),(2,False),(2,True)])
def test_actual_workflow_passes_binding_to_save_and_retains_refusal(monkeypatch,tmp_path,version,fail):
    from simulation.adapters.hfss_construction import materials,geometry,boundaries,workflow
    case='ports_coarse'if version==1 else'a2_e8_ports_coarse'
    n,b=native(case,version)
    class Modeler(dict):pass
    n.modeler=Modeler({body:SimpleNamespace(solve_inside=True)for body in('signal','ground')})
    n.modeler.oeditor=n;n.modeler.object_names=[]
    def material_apply(app,source,backend,ctx):
        ctx.update(context());return {'material_definitions':deepcopy(ctx['material_readbacks'])}
    def geometry_apply(app,source,backend,ctx):
        n.modeler.object_names=list(n.ids);ctx['objects'].update({key:object()for key in n.ids})
        return {'fixture_only_geometry':True}
    monkeypatch.setattr(materials,'apply',material_apply);monkeypatch.setattr(geometry,'apply',geometry_apply)
    monkeypatch.setattr(boundaries,'apply',lambda *a,**k:{'fixture_only_boundaries':True})
    monkeypatch.setattr(workflow,'set_native_length_unit',lambda *a:{'fixture_only':True})
    setup=SimpleNamespace(name='pcb_line',auto_update=True,props={},update=lambda:True)
    n.create_setup=lambda **k:setup;n.wave_port=lambda **k:SimpleNamespace(name=k['name'])
    def save(value):Path(value).write_bytes(saved_bytes(n,version));return True
    n.save_project=save;n.analyze_setup=lambda *a:pytest.fail('Analyze is forbidden')
    backend=SimpleNamespace(HFSS_LENGTH_UNITS={'mm'},hfss_project_solution_type=lambda source:'Modal',
        material_definition_spec=load_backend().material_definition_spec,create_design_parameters=lambda *a:{},
        json_safe=lambda value:value,geometry_lowering_errors=lambda *a,**k:[],assignment_names=lambda value:[])
    for name in ('setup_frequency_errors','parameter_contract_errors','frequency_sweep_errors','setup_sweep_reference_errors',
        'port_excitation_errors','transform_errors','boolean_relation_errors','mesh_refinement_errors',
        'material_definition_errors','material_reference_errors','source_boundary_lowering_errors'):
        setattr(backend,name,lambda source:[])
    simir=canonical.bind(case)if version==1 else canonical.bind_v2(case)
    path=tmp_path/'CanonicalDesign.aedt'
    if fail:
        n.material_data['copper'][0]='NAME:foreign'
        with pytest.raises(workflow.BuildFailure)as caught:workflow.build_one(n,simir,tmp_path,path,backend=backend)
        diagnostic=caught.value.report['native_material_diagnostic']
        assert diagnostic['attempts'][0]['exact_GetData_argument']=='copper'
        assert diagnostic['attempts'][0]['raw_capture']['value'][0]=='NAME:foreign'
        assert diagnostic['pcb_line_partial_fields']['setup']['value']['setups']['ports_only']
        assert not path.exists()and not caught.value.report['accepted']
    else:
        result=workflow.build_one(n,simir,tmp_path,path,backend=backend)
        assert result['accepted']and result['pcb_line_saved']['verified']
        assert result['pcb_line_saved']['fresh_native']['material_bindings']==b
        assert not result['solver_launched']and not result['solve_requested']


@pytest.mark.parametrize('old,new',[(b"conductivity='0.02'",b"conductivity='2e-2S/m'"),
    (b"conductivity='58000000.0'",b"conductivity='5.8e7S/m'")])
def test_saved_material_equivalent_formats_use_same_policy(old,new):
    n,b=native();raw=saved_bytes(n,1);assert old in raw
    assert readback.verify_saved(raw.replace(old,new),n.source,observe(n,b),phase='saved_before_reopen')['verified']

@pytest.mark.parametrize('old,new',[(b"$begin 'copper'",b"$begin 'Copper'"),
    (b"conductivity='0.02'",b"conductivity='nanS/m'"),
    (b"conductivity='0.02'",b"conductivity='1e-999S/m'"),
    (b"conductivity='0.02'",b"conductivity='0.0201S/m'"),
    (b'MaterialValue=\'"copper"\'',b'MaterialValue=\'"PCB_Copper_58MSm"\''),
    (b'SolveInside=false',b'SolveInside=true'),(b"Name='signal'",b"Name='foreign'")])
def test_saved_identity_properties_and_assignments_are_independently_verified(old,new):
    n,b=native();raw=saved_bytes(n,1);assert old in raw
    if old==b"$begin 'copper'":
        changed=raw.replace(old,new).replace(b"$end 'copper'",b"$end 'Copper'")
    else:changed=raw.replace(old,new)
    with pytest.raises((ValueError,RuntimeError)):
        readback.verify_saved(changed,n.source,observe(n,b),phase='fresh_reopen_before_analyze')

def test_actual_postsolve_3d_reopen_consumer_keeps_binding_without_save(monkeypatch,tmp_path):
    from simulation.adapters.hfss_construction import pcb_line_3d as pcb3d,pcb_line_3d_fields as fields
    monkeypatch.setattr(pcb3d,'canonical',canonical)
    n,b=native('a2_e8_mesh0',2);path=tmp_path/'CanonicalDesign.aedt';path.write_bytes(saved_bytes(n,2))
    before=readback.verify_saved(path.read_bytes(),n.source,observe(n,b,2),phase='saved_before_reopen',source_contract=v2)
    built={'pcb_line_saved':before,'pcb_line_construction':{'native_source_geometry':{'material_bindings':b}}}
    n.desktop_class=SimpleNamespace(aedt_process_id=123,port=45000)
    n.save_project=lambda *a:pytest.fail('No Save during fresh reopen')
    project=SimpleNamespace(GetName=lambda:'CanonicalDesign');opened=['CanonicalDesign']
    class Desktop:
        def CloseProject(self,name):opened.remove(name)
        def GetProjectList(self):return list(opened)
        def OpenProject(self,name):opened.append('CanonicalDesign');return project
    monkeypatch.setattr(fields,'observe',lambda *a,**k:{'separate_field_stub':True})
    actual,result=pcb3d.reopen_observe(SimpleNamespace(oproject=project),canonical.bind_v2('a2_e8_mesh0'),path,
        state={},desktop=SimpleNamespace(odesktop=Desktop()),factory=lambda **k:n,port=45000,
        ownership={'process':{'process_id':123}},built=built,quantities=None)
    assert actual is n and result['saved_source']['verified']
    assert result['saved_source']['phase']=='fresh_reopen_after_analyze'
