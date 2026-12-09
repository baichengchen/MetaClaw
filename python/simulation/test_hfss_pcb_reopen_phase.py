"""Actual PCB readback caller phases; synthetic native getters, no solver."""
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical,pcb_line_3d as pcb
from simulation.test_hfss_pcb3d import fixture,saved
from simulation.test_hfss_pcb_line import NativeFixture,native_text

def built(native):
    return {'pcb_line_saved':{'verified':True,'phase':'saved_before_reopen'},
        'pcb_line_construction':{'native_source_geometry':{'material_bindings':native.material_bindings()}}}

def test_actual_post_analyze_reopen_caller_reaches_full_source_readback(monkeypatch,tmp_path):
    from simulation.adapters.hfss_construction import pcb_line_3d_fields as fields
    fresh=fixture('a2_e8_mesh0');path=tmp_path/'CanonicalDesign.aedt';path.write_bytes(saved(fresh))
    fresh.desktop_class=SimpleNamespace(aedt_process_id=123,port=45000)
    fresh.save_project=lambda *a,**k:pytest.fail('Fresh postAnalyze readback must never save')
    events=[];projects=['CanonicalDesign'];project=SimpleNamespace(GetName=lambda:'CanonicalDesign')
    class Desktop:
        def CloseProject(self,name):events.append(('close',name));projects.remove(name)
        def GetProjectList(self):return list(projects)
        def OpenProject(self,name):events.append(('open',name));projects.append('CanonicalDesign');return project
    def factory(**kwargs):
        assert kwargs['aedt_process_id']==123 and kwargs['port']==45000 and kwargs['new_desktop']is False
        return fresh
    def database(simir,actual_path,actual_fresh,state,**kwargs):
        assert actual_path==path and actual_fresh is fresh;events.append(('database',state))
        return {'scope':'Separate database boundary; not native evidence'}
    monkeypatch.setattr(fields,'observe',database)
    actual,result=pcb.reopen_observe(SimpleNamespace(oproject=project),canonical.bind_v2('a2_e8_mesh0'),path,
        state={'completed_Analyze_fixture':True},desktop=SimpleNamespace(odesktop=Desktop()),factory=factory,
        port=45000,ownership={'process':{'process_id':123}},built=built(fresh),quantities=None)
    assert actual is fresh and result['saved_source']['verified']is True
    assert result['saved_source']['phase']=='fresh_reopen_after_analyze'
    assert [event[0]for event in events]==['close','open','database']

@pytest.mark.parametrize('case',['ports_coarse','ports_fine'])
def test_existing_ports_callers_keep_before_analyze_default(tmp_path,case):
    native=NativeFixture(case);path=tmp_path/'CanonicalDesign.aedt';path.write_bytes(native_text(native))
    native.save_project=lambda *a,**k:pytest.fail('Fresh default reader must never save')
    result=canonical.verify_reopened(native,canonical.bind(case),path,built(native))
    assert result['phase']=='fresh_reopen_before_analyze'and result['verified']is True

def test_after_phase_preserves_equivalent_units_and_original_saved_receipt(tmp_path):
    native=fixture('a2_e8_mesh0');path=tmp_path/'CanonicalDesign.aedt';path.write_bytes(saved(native))
    native.powers[0]='1000mW';native.phases[0]='0rad'
    result=canonical.verify_reopened(native,canonical.bind_v2('a2_e8_mesh0'),path,built(native),phase='fresh_reopen_after_analyze')
    assert result['phase']=='fresh_reopen_after_analyze'
    for phase in ('saved_before_reopen','unknown',True):
        with pytest.raises(ValueError):canonical.verify_reopened(native,canonical.bind_v2('a2_e8_mesh0'),path,built(native),phase=phase)
    with pytest.raises(ValueError,match='saved-before-reopen'):
        canonical.verify_reopened(native,canonical.bind_v2('a2_e8_mesh0'),path,
            {'pcb_line_saved':{'verified':True,'phase':'fresh_reopen_after_analyze'}},phase='fresh_reopen_after_analyze')

@pytest.mark.parametrize('mutation',['geometry','material','power','nonfinite','underflow'])
def test_post_phase_still_refuses_changed_or_invalid_native_source(tmp_path,mutation):
    native=fixture('a2_e8_mesh0');path=tmp_path/'CanonicalDesign.aedt';path.write_bytes(saved(native))
    if mutation=='geometry':native.bounds['signal'][5]+=.001
    elif mutation=='material':native.mat['signal']='pec'
    else:native.powers[0]={'power':'1.01W','nonfinite':'nanW','underflow':'1e-999W'}[mutation]
    with pytest.raises(ValueError):
        canonical.verify_reopened(native,canonical.bind_v2('a2_e8_mesh0'),path,built(native),phase='fresh_reopen_after_analyze')
