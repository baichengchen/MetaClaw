"""Native-shaped read-only port evidence fixtures; no native or solver work."""
from copy import deepcopy
import json
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction import pcb_port_solution_observation as c


class Node:
    def __init__(self, props=None, children=None):
        self.props = props or {}; self.children = children or {}
    def GetPropNames(self): return list(self.props)
    def GetPropValue(self, name): return self.props[name]
    def GetChildNames(self): return list(self.children)
    def GetChildObject(self, name): return self.children[name]


class Data:
    def __init__(self, passes=False): self.passes=passes; self.released=False
    def GetDataExpressions(self): return list(c.ZO)
    def GetSweepNames(self): return ['Freq','Pass'] if self.passes else ['Freq']
    def GetSweepUnits(self, name): return 'MHz' if name=='Freq' else ''
    def GetSweepValues(self, name, si):
        assert si is False
        return [14010.] if name=='Freq' else [1.,2.,3.]
    def GetDesignVariationKey(self): return []
    def GetDesignVariableNames(self): return []
    def IsPerQuantityPrimarySweep(self): return False
    def IsDataComplex(self, expression): return True
    def GetDataUnits(self, expression): return 'ohm'
    def GetRealDataValues(self, expression, si):
        assert type(si) is bool and si is True and expression in c.ZO
        return [50.,50.1,50.10001] if self.passes else [50.]
    def GetImagDataValues(self, expression, si):
        assert type(si) is bool and si is True
        return [.1,.1,.1] if self.passes else [.1]
    def ReleaseData(self): self.released=True


class Report:
    def __init__(self, data): self.data=data; self.calls=[]
    def GetAvailableSolutions(self, kind):
        assert kind=='Modal Solution Data'; return ['pcb_line : PortOnly']
    def GetAllCategories(self, *args):
        assert args==('Modal Solution Data','Rectangular Plot','pcb_line : PortOnly','')
        return ['Unrelated','Port Zo']
    def GetAllQuantities(self,*args):
        self.calls.append(args)
        return ['S(P1:1,P1:1)'] if args[-1]=='Unrelated' else list(c.ZO)
    def GetSolutionDataPerVariation(self,*args):
        assert args==('Modal Solution Data','pcb_line : PortOnly',['Domain:=','Sweep'],['Freq:=',['14.01GHz']],list(c.ZO))
        return [self.data]


def native(passes=False):
    data=Data(passes); report=Report(data)
    profile=Node(children={'pcb_line':Node(props={'Stopping Reason':'uninterpreted native diagnostic','Completed':True})})
    design=Node(children={'results':Node(children={'profile':profile})})
    design.GetModule=lambda name: report if name=='ReportSetup' else pytest.fail('unadmitted module')
    design.GetNominalVariation=lambda:''
    return SimpleNamespace(odesign=design),data,report


def collect(app, *, source_request, output):
    from simulation.adapters.hfss_construction.pcb_line_canonical import bind_v2
    return c.collect(app,source_request=source_request,output=output,
        source_context=c.port_context(bind_v2('a2_e8_ports_coarse')))


def actual_summary(path, source='source'):
    path.mkdir(parents=True,exist_ok=False)
    app,_,_=native()
    return collect(app,source_request=source,output=path)


@pytest.mark.parametrize('passes',[False,True])
def test_all_six_modes_actual_axes_units_and_every_category_are_retained(tmp_path,passes):
    app,data,report=native(passes)
    value=collect(app,source_request='source',output=tmp_path)
    assert c.validate_summary(value,'source') and data.released
    assert len(report.calls)==1 and report.calls[0][-1]=='Port Zo'and value['profile_tree_available']is False
    assert value['available_categories']==['Unrelated','Port Zo']
    if passes:
        assert value['unsupported']and not value['datasets']
        return
    assert len(value['datasets'])==1 and len(value['datasets'][0]['modes'])==6
    assert value['datasets'][0]['axes']['Freq']['values']==[14.01e9]
    assert value['datasets'][0]['per_pass_available']is passes
    assert all(value[k]is False for k in ['native_2d_convergence_verified','native_stopping_reason_verified','physical_qualified'])
    rows=[json.loads(x)for x in (tmp_path/'native-port-solution-observation.jsonl').read_text().splitlines()]
    assert rows[0]['kind']=='binding'and rows[-1]['kind']=='terminal'
    assert any(r.get('method')=='Data.GetImagDataValues'for r in rows)
    assert not any(r.get('kind')=='native_profile_tree'for r in rows)
    assert value['datasets'][0]['reported_Zo_adjacent_change_percent'] is not None if passes else value['datasets'][0]['reported_Zo_adjacent_change_percent']is None


@pytest.mark.parametrize('fault',['wrong_frequency','missing_frequency_unit','wrong_axis','bool','nan','false_imag','missing_mode','extra_mode','pass_hole','row_count','wrong_impedance_dimension','wrong_variation','underflow','zero'])
def test_bad_or_unknown_native_data_is_retained_without_mode_admission(tmp_path,fault):
    app,data,report=native(False)
    if fault=='wrong_frequency':data.GetSweepValues=lambda name,si:[13.]if name=='Freq'else[1,2,3]
    elif fault=='missing_frequency_unit':data.GetSweepUnits=lambda name:''
    elif fault=='wrong_axis':data.GetSweepNames=lambda:['Distance']
    elif fault=='bool':data.GetRealDataValues=lambda *args:[True]
    elif fault=='nan':data.GetRealDataValues=lambda *args:[float('nan')]
    elif fault=='false_imag':data.GetImagDataValues=lambda *args:False
    elif fault=='missing_mode':data.GetDataExpressions=lambda:list(c.ZO[:-1])
    elif fault=='extra_mode':data.GetDataExpressions=lambda:list(c.ZO)+['Zo(foreign:1)']
    elif fault=='pass_hole':data.GetSweepNames=lambda:['Freq','Pass']
    elif fault=='row_count':data.GetRealDataValues=lambda *args:[50.,51.]
    elif fault=='wrong_impedance_dimension':data.GetDataUnits=lambda *args:'GHz'
    elif fault=='wrong_variation':data.GetDesignVariationKey=lambda:'foreign=1'
    elif fault=='underflow':data.GetRealDataValues=lambda *args:['1e-999']
    elif fault=='zero':
        data.GetRealDataValues=lambda *args:[0.]
        data.GetImagDataValues=lambda *args:[0.]
    value=collect(app,source_request='source',output=tmp_path)
    assert data.released and value['native_2d_convergence_verified']is False
    assert value['unsupported']and not value['datasets']
    assert value['profile_tree_available']is False and value['raw_queries_complete']
    assert 'native_float' in (tmp_path/'native-port-solution-observation.jsonl').read_text() if fault=='nan' else True


def test_prior_profile_tree_is_not_reprobed_or_guessed_as_a_stop_reason(tmp_path):
    app,_,_=native()
    profile=app.odesign.children['results'].children['profile']
    profile.children['pcb_line'].props={'StopReason':7,'DeltaZo':float('nan'),'ForeignNativeField':{'shape':[1,2]}}
    app.odesign.GetChildObject=lambda *args:pytest.fail('prior source-bound tree must not be re-probed')
    value=collect(app,source_request='source',output=tmp_path)
    text=(tmp_path/'native-port-solution-observation.jsonl').read_text()
    assert 'native_profile_tree'not in text
    assert 'Not repeated in /3'in value['profile_tree_scope']
    assert value['native_stopping_reason_verified']is False


def test_keyboard_interrupt_propagates_with_closed_partial_ledger_and_no_profile_queries(tmp_path):
    app,data,_=native()
    def interrupt(*args):raise KeyboardInterrupt('actual cancellation fixture')
    data.GetDataExpressions=interrupt
    with pytest.raises(KeyboardInterrupt):collect(app,source_request='source',output=tmp_path)
    assert data.released
    path=tmp_path/'native-port-solution-observation.jsonl'
    text=path.read_text();assert 'KeyboardInterrupt'in text and 'Profile.Get'not in text and 'native_profile_tree'not in text
    with path.open('a')as stream:stream.write('')


def test_late_native_call_refuses_and_keeps_raw_value(tmp_path,monkeypatch):
    app,_,report=native();clock=[0.]
    monkeypatch.setattr(c.time,'monotonic',lambda:clock[0])
    original=report.GetAvailableSolutions
    def late(kind):clock[0]=61.;return original(kind)
    report.GetAvailableSolutions=late
    with pytest.raises(c.BudgetFailure,match='elapsed'):collect(app,source_request='source',output=tmp_path)
    assert 'pcb_line : PortOnly'in(tmp_path/'native-port-solution-observation.jsonl').read_text()


def test_roster_and_raw_limits_fail_without_silently_truncating(tmp_path,monkeypatch):
    app,_,report=native()
    report.GetAllCategories=lambda *args:['same','same']
    value=collect(app,source_request='source',output=tmp_path)
    assert value['unsupported']and value['native_2d_convergence_verified']is False
    with pytest.raises(c.BudgetFailure):c.raw([0]*4097)
    changed=deepcopy(value);changed['native_2d_convergence_verified']=True
    assert not c.validate_summary(changed,'source')and not c.validate_summary(value,'foreign')


def test_actual_unsupported_getter_must_never_be_called(tmp_path):
    app,data,_=native()
    data.IsPerQuantityPrimarySweep=lambda:pytest.fail('actual v242 unsupported getter called')
    value=collect(app,source_request='source',output=tmp_path)
    assert len(value['datasets'])==1 and not value['unsupported']
    assert value['datasets'][0]['native_variation_key']==[]
    assert 'IsPerQuantityPrimarySweep'not in(tmp_path/'native-port-solution-observation.jsonl').read_text()


def test_native_real_only_classification_avoids_unsupported_imaginary_getter(tmp_path):
    app,data,_=native()
    data.IsDataComplex=lambda expression:False
    data.GetImagDataValues=lambda *args:pytest.fail('real-only native getter must not be probed')
    value=collect(app,source_request='source',output=tmp_path)
    assert len(value['datasets'])==1 and not value['unsupported']
    for mode in value['datasets'][0]['modes']:
        assert mode['imag_ohm']==[0.]and mode['native_IsDataComplex']is False
        assert mode['imaginary_values_native']is False and mode['imaginary_zero_authority']


@pytest.mark.parametrize('key',[None,False,{},['foreign=1'],'foreign=1'])
def test_unknown_nominal_variation_is_not_an_empty_default(tmp_path,key):
    app,data,_=native();data.GetDesignVariationKey=lambda:key
    value=collect(app,source_request='source',output=tmp_path)
    assert value['unsupported']and not value['datasets']
    text=(tmp_path/'native-port-solution-observation.jsonl').read_text()
    assert 'GetRealDataValues'in text and 'GetImagDataValues'in text


def test_nonempty_design_variable_roster_cannot_borrow_empty_nominal(tmp_path):
    app,data,_=native();data.GetDesignVariableNames=lambda:['foreign']
    value=collect(app,source_request='source',output=tmp_path)
    assert value['unsupported']and not value['datasets']


def test_source_reference_and_polarity_remain_bound_in_summary(tmp_path):
    app,_,_=native();value=collect(app,source_request='source',output=tmp_path)
    assert value['source_port_context']['native_modes']==3
    for change in ['reference','definition','polarity']:
        changed=deepcopy(value);waveform=changed['source_port_context']['source_excitations'][0]['waveform']
        if change=='reference':waveform['impedance']['value']=75
        elif change=='definition':waveform['characteristic_impedance']='Zvi'
        else:waveform['integration_line']['start'],waveform['integration_line']['end']=waveform['integration_line']['end'],waveform['integration_line']['start']
        assert not c.validate_summary(changed,'source')


@pytest.mark.parametrize('native_unit',['','ohm','mOhm'])
def test_explicit_native_SI_values_are_never_converted_by_raw_unit_prefix(tmp_path,native_unit):
    app,data,_=native();data.GetDataUnits=lambda expression:native_unit
    calls=[]
    def real(expression,si):
        calls.append((expression,si,type(si)));return [.05]
    def imag(expression,si):
        calls.append((expression,si,type(si)));return [-.002]
    data.GetRealDataValues=real;data.GetImagDataValues=imag
    value=collect(app,source_request='source',output=tmp_path)
    assert c.validate_summary(value,'source')and not value['unsupported']
    assert len(calls)==12 and all(v is True and t is bool for _,v,t in calls)
    for mode in value['datasets'][0]['modes']:
        assert mode['native_unit']==native_unit and mode['real_ohm']==[.05]and mode['imag_ohm']==[-.002]
        assert mode['storage_unit']=='ohm'and mode['getter_siValue']is True
        assert mode['SI_storage_authority']==c.SI_STORAGE
    rows=[json.loads(line)for line in(tmp_path/'native-port-solution-observation.jsonl').read_text().splitlines()]
    observed=[r for r in rows if r.get('method')in('Data.GetRealDataValues','Data.GetImagDataValues')]
    assert len(observed)==12 and all(r['args'][1]is True and r['args_types'][1]=='bool'for r in observed)


@pytest.mark.parametrize('expression,si,context',[
    ('Zo(foreign:1)',True,c.SI_STORAGE),('Zo(P1:1)',False,c.SI_STORAGE),
    ('Zo(P1:1)',1,c.SI_STORAGE),('Zo(P1:1)',True,None),('Zo(P1:1)',True,{})])
def test_unknown_expression_or_nonSI_context_cannot_admit_blank_units(expression,si,context):
    with pytest.raises(c.Unavailable):
        c._si_impedance_values([.05],'',expression=expression,si_value=si,storage_context=context)


def test_generic_blank_unit_and_old_False_values_remain_unqualified():
    with pytest.raises(c.Unavailable):c._quantity_values([51.61549323201577],'','impedance')
    with pytest.raises(c.Unavailable):
        c._si_impedance_values([51.61549323201577],'',expression='Zo(P1:1)',si_value=False,storage_context=c.SI_STORAGE)


def test_SI_storage_authority_and_old_schema_cannot_be_relabelled(tmp_path):
    value=actual_summary(tmp_path/'actual')
    for change in('schema','flag','dimension','unit'):
        bad=deepcopy(value)
        if change=='schema':bad['schema']='metaclaw.pcb-port-solution-observation/2'
        elif change=='flag':bad['SI_storage_authority']['siValue']=False
        elif change=='dimension':bad['SI_storage_authority']['dimension']='voltage'
        else:bad['SI_storage_authority']['unit']='mOhm'
        assert not c.validate_summary(bad,'source')
    for field,changed in [('getter_siValue',False),('storage_unit','mOhm'),('SI_storage_authority',{})]:
        bad=deepcopy(value);bad['datasets'][0]['modes'][0][field]=changed
        assert not c.validate_summary(bad,'source')
    bad=deepcopy(value);bad['SI_storage_authority']['siValue']=1
    assert not c.validate_summary(bad,'source')
