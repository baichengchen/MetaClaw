"""Direct native SI readback regressions; native doubles are source proof only."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import coax_lf_checkpoint as checkpoint
from simulation.adapters.hfss_construction import coax_lf_checkpoint_run as run
from simulation.adapters.hfss_construction import coax_lf_expression as lf
from simulation.adapters.hfss_construction import canonical_design as design
from simulation.test_hfss_coax_lf_checkpoint import source, scratch
from simulation.test_hfss_coax_lf_observer_v2 import Data
from simulation.test_hfss_coax_lf_checkpoint_padding import context


class NativePower:
    def __init__(self,data,unit,*,padded=False):
        self.data=data;self.unit=unit;self.calls=[]
        self.values=[.002+i*1e-6 for i in range(8)] if padded else [.002]
        if padded:self.values += [float('nan')]*4
    def GetDataExpressions(self):return [self.data.name]
    def GetDesignVariableNames(self):return list(self.data.active_variation)
    def GetDesignVariableValue(self,name,si):
        assert si is False
        return self.data.active_variation[name]
    def GetDesignVariableUnits(self,name):return self.data.units_sweeps[name]
    def GetSweepNames(self):return list(self.data.intrinsics)
    def GetSweepUnits(self,name):return self.data.units_sweeps[name]
    def GetSweepValues(self,name,si):
        assert si is False
        return self.data.intrinsics[name]
    def GetDataUnits(self,name):assert name==self.data.name;return self.unit
    def IsDataComplex(self,name):assert name==self.data.name;return False
    def GetRealDataValues(self,name,si):
        assert name==self.data.name
        self.calls.append((name,si))
        assert si is True
        return self.values
    def GetImagDataValues(self,*args):pytest.fail('native explicitly real data has no imaginary call')


def app(unit='',*,padded=False):
    expression='ExprCache('+lf.EXPRESSION+'1)' if padded else lf.EXPRESSION
    data=Data(expression,modal=padded,passes=padded,unit=unit)
    if padded:data.axis=list(range(1,13));data.intrinsics['Pass']=data.axis
    native=NativePower(data,unit,padded=padded);data._original_data=[native]
    actual=SimpleNamespace(post=SimpleNamespace(get_solution_data=lambda **kwargs:data))
    ledger=[]
    return run.ObservationApp(actual,ledger),data,native,ledger


@pytest.mark.parametrize('unit',['','W','mW'])
def test_actual_facade_report_preserves_raw_units_without_double_scaling(scratch,unit):
    facade,data,native,ledger=app(unit)
    raw,observed=run.report(facade,lf.EXPRESSION,'Fields','coax_full_network:LastAdaptive',scratch,
        frequency='100MHz',observation_version=3)
    result=lf.explicit_loss(raw,observed,si_storage_context=lf.SI_POWER_STORAGE)
    assert result['loss_w']==[.002] and result['native_unit']==unit
    assert result['physical_unit_qualified'] is True and result['unit_fallback_used'] is False
    assert native.calls==[(lf.EXPRESSION,True)]
    assert any(row.get('method')=='GetRealDataValues' and row['arguments'][-1]=='True' for row in ledger)
    assert json.loads((scratch/(lf.EXPRESSION+'-raw.json')).read_text())['getter_siValue'] is True
    with pytest.raises(ValueError):facade.post.get_solution_data()._original_data


def test_actual_padded_report_retains_all_native_si_slots_but_only_independent_completed_rows(scratch):
    facade,data,native,_=app(padded=True)
    raw,observed=run.report(facade,data.name,'Modal Solution Data','coax_full_network : AdaptivePass',scratch,
        frequency='100MHz',passes=True,observation_version=3,padding_context_provider=context)
    power=lf.explicit_loss(raw,observed,si_storage_context=lf.SI_POWER_STORAGE)
    assert power['loss_w']==native.values[:8]
    assert raw['pass_values']==list(range(1,9))
    retained=json.loads((scratch/(data.name+'-raw.json')).read_text())
    assert retained['real_representations'][8:]==['nan']*4
    assert raw['native_pass_padding']['independent_native_context']['convergence_verified'] is False


@pytest.mark.parametrize('change',['extra_variation','extra_expression','axis','unit','complex','shape','foreign'])
def test_native_si_getter_refuses_ambiguous_or_unbound_data(change,scratch):
    facade,data,native,_=app()
    expression=lf.EXPRESSION
    if change=='extra_variation':data._original_data.append(native)
    if change=='extra_expression':native.GetDataExpressions=lambda:[expression,'foreign']
    if change=='axis':native.GetSweepValues=lambda *args:[.2]
    if change=='unit':native.GetDataUnits=lambda *args:'V'
    if change=='complex':native.IsDataComplex=lambda *args:1
    if change=='shape':native.values.append(.003)
    if change=='foreign':expression='ExprPctGoal('+lf.EXPRESSION+'1)'
    proxy=facade.post.get_solution_data()
    with pytest.raises(ValueError):proxy.get_power_expression_si(expression)


@pytest.mark.parametrize('value',[0.,-1.,float('nan'),float('inf'),True])
def test_si_power_finite_positive_physical_gate_is_unchanged(value):
    raw=dict(expression=lf.EXPRESSION,native_unit='',real_values=[value],
        getter_siValue=True,SI_storage_authority=deepcopy(lf.SI_POWER_STORAGE))
    with pytest.raises(ValueError):lf.explicit_loss(raw,{},si_storage_context=lf.SI_POWER_STORAGE)


def test_old_blank_unit_and_explicit_prefix_semantics_unchanged():
    assert 'loss_w' not in lf.explicit_loss(dict(native_unit='',real_values=[2.]),{})
    assert lf.explicit_loss(dict(native_unit='mW',real_values=[2.]),{})['loss_w']==[.002]
    raw=dict(expression=lf.EXPRESSION,native_unit='',real_values=[.002],getter_siValue=True,
        SI_storage_authority=dict(lf.SI_POWER_STORAGE,siValue=1))
    with pytest.raises(ValueError):lf.explicit_loss(raw,{},si_storage_context=raw['SI_storage_authority'])
    with pytest.raises(ValueError):lf.explicit_loss(raw,{},si_storage_context=lf.SI_POWER_STORAGE)


def test_v3_canonical_plan_and_query_result_have_exact_version_and_no_solve_authority():
    value=source();value['metadata']['coax_coupling'][checkpoint.KEY]['action']=checkpoint.ACTION_V3
    from simulation.adapters.hfss_construction import coax_coupling
    value=coax_coupling.canonical_input(value)
    plan=coax_coupling.plan(value)
    assert plan['accepted'] is True and plan['profile']==checkpoint.PROFILE_V3
    assert plan['native_Analyze_allowed'] is False and plan['continuation_authorized'] is False
    result=dict(schema='metaclaw.coax-lf3-copy-reopen-observation/3',accepted=True,Analyze_calls=0,
        original_terminal_receipt_fabricated=False,continuation_authorized=False,observation_version=3,
        run_id='new-owner',engine_seconds=0,query_contract_complete=True,ordinary_solve_success=False,
        checkpoint_usable=False,convergence_verified=False,physical_qualified=False)
    assert design.validate_lf_checkpoint_query_result(result,version=3,run_id='new-owner')
    with pytest.raises(ValueError):design.validate_lf_checkpoint_query_result(result,version=2,run_id='new-owner')


@pytest.mark.parametrize('queries',[False,True])
def test_v3_actual_sealed_outer_consumer_preserves_query_only_scope(scratch,queries):
    from simulation.test_hfss_coax_lf_checkpoint_hooks import v2_outer,private_query_result
    campaign,prepared,execution,report=v2_outer(scratch,queries)
    prepared.simir['metadata']['coax_coupling'][checkpoint.KEY]['action']=checkpoint.ACTION_V3
    from simulation.adapters.hfss_construction import coax_coupling
    prepared.simir=coax_coupling.canonical_input(prepared.simir)
    observation=report['coax_lf_checkpoint_observation']
    observation.update(schema='metaclaw.coax-lf3-canonical-observation/3',action=checkpoint.ACTION_V3,
        observation_version=3,source_scope=dict(design_kind='uniform_coax',
            request_sha256=prepared.simir['metadata']['canonical_design']['request_sha256']))
    if queries:observation['result']=private_query_result(3,prepared.run_id)
    evidence=scratch/'evidence';evidence.mkdir()
    (evidence/'hfss-run-report.yaml').write_text(json.dumps(report))
    (evidence/'hfss-output-manifest.yaml').write_text(json.dumps(dict(success=False)))
    leases=campaign.cr._LeaseSet()
    try:
        execution.run_report_identity=campaign.cr._snapshot_terminal_artifact(root=scratch,
            relative_path='evidence/hfss-run-report.yaml',label='native report',leases=leases)
        execution.output_manifest_identity=campaign.cr._snapshot_terminal_artifact(root=scratch,
            relative_path='evidence/hfss-output-manifest.yaml',label='output manifest',leases=leases)
        result=campaign.result_from_run(prepared,execution)
        assert result['schema']=='metaclaw.hfss-lf3-checkpoint-observation-result/3'
        assert result['query_contract_complete'] is queries
        assert result['success'] is result['solver_execution_verified'] is result['scientific_validation_verified'] is False
        assert result['continuation_authorized'] is result['checkpoint_usable'] is False
    finally:assert leases.close()
    for path in evidence.iterdir():path.chmod(0o600)
