"""Native-shaped transport/source callers; no Desktop/license/Analyze."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json
import pytest
from simulation.adapters.hfss_construction import coax_lf_continuation_query as m
from simulation.adapters.hfss_construction import coax_lf_continuation_floor_cow as cow
from simulation.adapters.hfss_construction import coax_lf_continuation as c,coax_lf_continuation_floor as floor
from simulation.adapters.hfss_construction import coax_coupling as coax,data_protocol as protocol

class Dataset:
    def __init__(self,expr,variables,*,passes=False,unit='',complex_value=True):
        self.expr=expr;self.variables=variables;self.unit=unit;self.complex=complex_value;self.calls=[]
        self.axes={'Freq':[1e8],**({'Pass':list(range(1,9))+[9,10,11,12]}if passes else{})}
        if expr==m.lf.EXPRESSION:self.axes['Phase']=[0.]
        self.real=[1e-5]*len(self.axes.get('Pass',[1]));self.imag=[0.]*len(self.real)
        if passes:self.real[-4:]=[float('nan')]*4;self.imag[-4:]=[float('nan')]*4
    def GetDataExpressions(self):return [self.expr]
    def GetDesignVariableNames(self):return list(self.variables)
    def GetSweepNames(self):return list(self.axes)
    def GetSweepValues(self,name,si):assert si is False;return self.axes[name]
    def GetSweepUnits(self,name):return {'Freq':'Hz','Pass':'','Phase':'deg'}[name]
    def GetDesignVariableValue(self,name,si):assert si is False;return self.variables[name]
    def GetDesignVariableUnits(self,name):return 'W'
    def GetDataUnits(self,expr):assert expr==self.expr;return self.unit
    def IsDataComplex(self,expr):assert expr==self.expr;return self.complex
    def GetRealDataValues(self,expr,si):self.calls.append(('real',expr,si));return self.real
    def GetImagDataValues(self,expr,si):self.calls.append(('imag',expr,si));return self.imag
    def ReleaseData(self):self.calls.append(('release',));return None

def backend(messages=None):
    messages=[]if messages is None else messages
    def delta(before,after):
        remaining=list(before);result=[]
        for value in after:
            if value in remaining:remaining.remove(value)
            else:result.append(value)
        return result
    return SimpleNamespace(solver_error_message_snapshot=lambda app:list(messages),solver_message_delta=delta)

def raw_app(dataset):
    calls=[]
    def query(*args):calls.append(deepcopy(args));return [dataset]
    return SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name:SimpleNamespace(GetSolutionDataPerVariation=query))),calls

def variables(passes=False,common=False):
    values=m.lf.COMMON if common else m.NOMINAL
    return {'Freq':['100MHz'],**({'Phase':['0deg']}if common else{}),
        **{k:[v]for k,v in values.items()},**({'Pass':['All']}if passes else{})}

def test_actual_native_transport_has_exact_nominal_family_no_auto_phase(tmp_path):
    native=Dataset('S(1,1)',{'postCoaxP1':1.,'postCoaxP2':0.})
    app,calls=raw_app(native);ledger=[]
    data=m.acquire(app,'S(1,1)','Modal Solution Data','coax_full_network:LastAdaptive','Freq',variables(),ledger)
    assert calls==[('Modal Solution Data','coax_full_network:LastAdaptive',['Domain:=','Sweep'],
        ['Freq:=',['100MHz'],'postCoaxP1:=',['1W'],'postCoaxP2:=',['0W']],['S(1,1)'])]
    assert data.active_variation=={'postCoaxP1':1.,'postCoaxP2':0.}
    assert 'Phase'not in data.intrinsics and ledger[0]['actual_native_arguments_captured']is True
    data.close();assert native.calls==[('release',)]

def test_common_nominal_selector_is_current_readback_not_a_fake_variation(tmp_path):
    native=Dataset(m.lf.EXPRESSION,{'postCoaxP1':.5,'postCoaxP2':.5},unit='mW')
    native.real=[.05];app,calls=raw_app(native);ledger=[]
    data=m.acquire(app,m.lf.EXPRESSION,'Fields','coax_full_network : LastAdaptive','Freq',variables(common=True),ledger,common=True)
    raw=data.get_power_expression_si(m.lf.EXPRESSION)
    assert raw['real_values']==[.05]and raw['native_unit']=='mW'and raw['getter_siValue']is True
    assert calls[0][2]==[]and calls[0][3][-4:]==['postCoaxP1:=',['Nominal'],'postCoaxP2:=',['Nominal']]
    assert native.calls==[('real',m.lf.EXPRESSION,True),('imag',m.lf.EXPRESSION,True)]
    data.close()

@pytest.mark.parametrize('change',['phase','extra','wrongPP','unknownexpr','wrongcategory','wrongsolution'])
def test_bad_request_never_reaches_native(change):
    native=Dataset('S(1,1)',{'postCoaxP1':1.,'postCoaxP2':0.});app,calls=raw_app(native)
    var=variables();expr='S(1,1)';category='Modal Solution Data';solution='coax_full_network:LastAdaptive'
    if change=='phase':var['Phase']=['All']
    if change=='extra':var['other']=['1']
    if change=='wrongPP':var['postCoaxP1']=['0.5W']
    if change=='unknownexpr':expr='Mag_E'
    if change=='wrongcategory':category='Fields'
    if change=='wrongsolution':solution='coax_full_network:AllHarmonics'
    with pytest.raises(ValueError):m.acquire(app,expr,category,solution,'Freq',var,[])
    assert not calls

@pytest.mark.parametrize('change',['wrongPP','missingPP','extraPP','wrongFreq','boolFreq','nonfiniteFreq','underflowFreq','wrongunit','extraRows'])
def test_returned_context_and_axis_are_independently_checked(tmp_path,change):
    native=Dataset('S(1,1)',{'postCoaxP1':1.,'postCoaxP2':0.})
    if change=='wrongPP':native.variables['postCoaxP1']=.5
    if change=='missingPP':native.variables.pop('postCoaxP1')
    if change=='extraPP':native.variables['foreign']=1.
    if change=='wrongFreq':native.axes['Freq']=[14.01e9]
    if change=='boolFreq':native.axes['Freq']=[True]
    if change=='nonfiniteFreq':native.axes['Freq']=[float('nan')]
    if change=='underflowFreq':native.axes['Freq']=['1e-999Hz']
    if change=='wrongunit':native.GetSweepUnits=lambda name:'W'
    if change=='extraRows':native.axes['Freq']=[1e8,2e8];native.real=[1.,2.];native.imag=[0.,0.]
    app,_=raw_app(native)
    with pytest.raises(ValueError):m.report(app,'S(1,1)','Modal Solution Data','coax_full_network:LastAdaptive',tmp_path,
        frequency='100MHz',observation_version=3,ledger=[])
    assert native.calls[-1]==('release',)

def test_equivalent_native_frequency_units_pass(tmp_path):
    native=Dataset('S(1,1)',{'postCoaxP1':1.,'postCoaxP2':0.});native.axes['Freq']=[.1]
    native.GetSweepUnits=lambda name:'GHz'
    app,_=raw_app(native)
    raw,context=m.report(app,'S(1,1)','Modal Solution Data','coax_full_network:LastAdaptive',tmp_path,
        frequency='100MHz',observation_version=3,ledger=[])
    assert context['returned_primary_axis']['physical_values']==[1e8]

@pytest.mark.parametrize('operation',['duplicate','raised','cancel','beforefail','afterfail'])
def test_full_error_fence_preserves_delta_and_cancellation(tmp_path,operation):
    messages=['old'];b=backend(messages);calls=[]
    if operation in('beforefail','afterfail'):
        count=[0]
        def snapshot(app):
            count[0]+=1
            if count[0]==(1 if operation=='beforefail'else 2):raise OSError('native snapshot failed')
            return list(messages)
        b.solver_error_message_snapshot=snapshot
    error=KeyboardInterrupt if operation=='cancel'else OSError if operation in('raised','beforefail','afterfail')else ValueError
    with pytest.raises(error):
        with m.error_fence(None,b,tmp_path/'fence'):
            calls.append('entered')
            if operation=='duplicate':messages.append('old')
            if operation=='raised':raise OSError('query failed')
            if operation=='cancel':raise KeyboardInterrupt('cancelled')
    terminal=json.loads((tmp_path/'fence/terminal.json').read_text())
    assert terminal['accepted']is False
    if operation=='duplicate':assert terminal['fresh_errors']==['old']
    if operation=='beforefail':assert calls==[]and 'before'not in terminal
    if operation=='cancel':assert terminal['operation_failure']['type']=='KeyboardInterrupt'
