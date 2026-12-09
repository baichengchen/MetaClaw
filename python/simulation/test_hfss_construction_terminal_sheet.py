from copy import deepcopy
import inspect
from types import SimpleNamespace as NS
import pytest
from simulation.adapters.hfss_construction import terminal_sheet as t


def fixture():
    target,signal,reference='source_port_sheet','source_terminal_sheet','reference_terminal_sheet'
    names={'target':target,'signal':signal,'reference':reference}
    line=[[0,0,-2.215],[.5,0,-2.215]]
    spec={'target_node':target,'signal_node':signal,'reference_node':reference,'integration_line':line,
        'impedance':50.0,'renormalize':True,'deembed':False}
    plan={'schema':t.SCHEMA,'excitation':{'id':'source_port'},'spec':spec,'target_node':target,'signal_node':signal,'reference_node':reference}
    objects={n:NS(name=n,id=21+i,object_type='Sheet',faces=[NS(id=141+i)],bounding_box=b)
        for i,(n,b) in enumerate([(target,[0,-.05,-2.215,.5,.05,-2.215]),
            (signal,[-.05,-.05,-2.215,.05,.05,-2.215]),(reference,[.45,-.05,-2.215,.55,.05,-2.215])])}
    class Modeler:
        object_names=list(objects)
        def __getitem__(self,n):return objects[n]
        def convert_to_selections(self,a,*args):return a
        def get_object_faces(self,name):return [141] if name==target else []
    parent=NS(name='source_port',type='Lumped Port',props={'Faces':[141],'ReferenceConductors':[reference],
        'IsWavePort':False,'DoDeembed':False,'RenormalizeAllTerminals':True})
    terminal=NS(name='source_port_T1',type='Terminal',props={'ParentBndID':'source_port','TerminalResistance':'50ohm'})
    hfss=NS(solution_type='Terminal',modeler=Modeler(),boundaries=[parent,terminal],
        oboundary=NS(GetBoundaryAssignment=lambda name:[141],GetExcitations=lambda:['source_port_T1','Lumped Port'],
            GetExcitationsOfType=lambda kind:['source_port_T1']),desktop_class=NS(aedt_version_id='2025.2'))
    context={'objects':objects,'frames':{},'length_unit':'mm'}
    return plan,names,hfss,context


def test_installed_pyaedt_uses_existing_sheet_face_without_geometry_creation():
    from ansys.aedt.core.hfss import Hfss
    plan,names,hfss,context=fixture();calls=[]
    hfss._get_unique_source_name=lambda name,kind:name
    def native_face(assignment,reference,name,**kwargs):
        calls.append({'face':assignment,'reference':reference,'name':name,**kwargs})
        return hfss.boundaries[0]
    hfss._create_port_terminal=native_face
    method=inspect.unwrap(Hfss.lumped_port)
    hfss.lumped_port=lambda **kw:method(hfss,**kw)
    def backend_call(proxy,*args):raise AssertionError('Modal registry contract must not wrap Terminal construction')
    backend=NS(object_name=lambda obj:obj.name,create_lumped_port_excitations=backend_call)
    result,proof=t.apply(hfss,{},backend,context,plan)
    assert result[0]['boundary_name']=='source_port' and proof['native']['verified']
    assert result[0]['native_registry']==[{'name':'source_port_T1','type':'Lumped Port'}]
    assert calls[0]['face']==141 and calls[0]['reference']==[names['reference']]
    assert proof['calls'][0]['actual']['assignment']==names['target']
    assert proof['calls'][0]['actual']['create_port_sheet'] is False
    assert proof['calls'][0]['actual']['integration_line']==plan['spec']['integration_line']
    assert proof['model_inventory_unchanged'] is True


@pytest.mark.parametrize('change',[
    lambda h:h.boundaries[0].props.update(Faces=[142]),
    lambda h:h.boundaries[0].props.update(ReferenceConductors=['other']),
    lambda h:h.boundaries[0].props.update(DoDeembed=True),
    lambda h:h.boundaries[0].props.update(RenormalizeAllTerminals=False),
    lambda h:h.boundaries[1].props.update(TerminalResistance='75ohm'),
    lambda h:h.boundaries.append(deepcopy(h.boundaries[1])),
    lambda h:setattr(h.oboundary,'GetBoundaryAssignment',lambda n:[142]),
    lambda h:setattr(h,'solution_type','Modal'),
    lambda h:setattr(h.oboundary,'GetExcitations',lambda:['source_port:1','Lumped Port']),
    lambda h:setattr(h.oboundary,'GetExcitations',lambda:['source_port_T1','Terminal']),
    lambda h:setattr(h.oboundary,'GetExcitations',lambda:['source_port_T1','Terminal','other','Terminal']),
    lambda h:setattr(h.oboundary,'GetExcitationsOfType',lambda kind:['other']),
    lambda h:setattr(h.modeler['source_terminal_sheet'],'bounding_box',[2,2,2,3,3,3]),
])
def test_target_reference_rf_and_native_endpoint_changes_are_rejected(change):
    plan,names,hfss,_=fixture();change(hfss)
    with pytest.raises(ValueError):t.verify(hfss,plan,names)


def test_selection_is_closed_and_default_is_inert():
    assert t.prepare({},None,backend=None) is None
    with pytest.raises(ValueError):t.prepare({}, {'source_id':'other'},backend=None)


def test_setup_uses_verified_parent_mapping_and_retains_actual_native_name():
    from simulation.adapters.hfss_construction.setups import verify_excitation_context
    plan,names,hfss,_=fixture()
    expected={'source_excitations':{'source_port':'lumped_port'},'source_port_names':['source_port']}
    with pytest.raises(RuntimeError,match='roster differs'):
        verify_excitation_context(hfss,expected)
    proof=verify_excitation_context(hfss,expected,terminal_sheet={'plan':plan,'names':names})
    assert proof['native_excitation_roster']==['source_port_T1','Lumped Port']
    assert proof['native_port_names']==['source_port_T1']
    assert proof['source_port_names']==['source_port']
    assert proof['terminal_source_mapping']['source_parent']=='source_port'
    assert verify_excitation_context(hfss,expected,terminal_sheet={'plan':plan,'names':names})==proof
    hfss.boundaries[1].props['ParentBndID']='other'
    with pytest.raises(ValueError):
        verify_excitation_context(hfss,expected,terminal_sheet={'plan':plan,'names':names})


def test_setup_parent_mapping_cannot_change_source_or_accept_extra_native_sources():
    from simulation.adapters.hfss_construction.setups import verify_excitation_context
    plan,names,hfss,_=fixture();binding={'plan':plan,'names':names}
    with pytest.raises(RuntimeError,match='parent differs'):
        verify_excitation_context(hfss,{'source_excitations':{'other':'lumped_port'}},terminal_sheet=binding)
    hfss.oboundary.GetExcitations=lambda:['source_port_T1','Lumped Port','other','Lumped Port']
    with pytest.raises(ValueError):
        verify_excitation_context(hfss,{'source_excitations':{'source_port':'lumped_port'}},terminal_sheet=binding)
