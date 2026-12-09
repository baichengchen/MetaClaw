from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import finding_reconciliation as findings


def audit():
    binding={'artifact_id':'geometry_test','design_id':'design_test','design_revision_id':'rev_0001',
        'architecture':'monolithic_on_die','stack_id':'test_stack'}
    return {'schema':'metahz.rfic-process-routing-audit/1',**binding,
        'instances':[{'component_id':'pa_ch_00','master_id':'master0','source_component_id':'pa_ch_00',
            'rotation_deg':0,'scale':1,'translation_um':[0,0]}],
        'masters':{'master0':{'coordinate_frame':'master_local_xy_um','report':{
            **binding,'component_id':'pa_ch_00','checker_revision':'synthetic_boundary_test',
            'nets':[{'net':'BODY','status':'open','terminal_ids':['pa_ch_00.Q.bn','pa_ch_00.TAP.pin'],
                'conductive_group_ids':['island1','island2']}],
            'blockers':[{'code':'DEVICE_TERMINAL_GEOMETRY_MISSING','detail':'missing access',
                'object_ids':['pa_ch_00.Q.bn']}]}}},
        'summary':{'open_net_count':1,'missing_device_terminal_count':1}}


def test_separate_counts_and_unresolved_overlap_not_two_proven_defects():
    result=findings.from_routing_audit(audit(),source_ref='synthetic/audit.json')
    assert result['counts']=={'open_logical_nets':1,'unresolved_device_accesses':1}
    assert result['unique_physical_defect_count'] is None
    assert result['relations']==[] and result['causes']==[]
    assert result['current_extraction']['status']=='NOT_EXECUTED'
    overlap=findings.candidate_overlaps(result)
    assert len(overlap)==1 and overlap[0]['common_cause_established'] is False


def test_changed_scope_preserves_namespaced_originals_and_instance_terminals():
    source=audit(); repeated=deepcopy(source['instances'][0])
    repeated['component_id']='pa_ch_01';repeated['translation_um']=[10,0]
    source['instances'].append(repeated)
    source['summary']={'open_net_count':2,'missing_device_terminal_count':2}
    result=findings.from_routing_audit(source,source_ref='synthetic/audit.json')
    assert len({f['id'] for f in result['findings']})==4
    target=[f for f in result['findings'] if f['component_id']=='pa_ch_01'][0]
    assert target['intended_terminal_ids']==['pa_ch_01.Q.bn','pa_ch_01.TAP.pin']
    assert target['source_terminal_ids']==['pa_ch_00.Q.bn','pa_ch_00.TAP.pin']
    assert result['unique_physical_defect_count'] is None


@pytest.mark.parametrize('mutation',['count','stale_revision','foreign_pin','duplicate_instance'])
def test_false_baseline_binding_rejected(mutation):
    value=audit()
    if mutation=='count':value['summary']['open_net_count']=0
    if mutation=='stale_revision':value['masters']['master0']['report']['design_revision_id']='wrong'
    if mutation=='foreign_pin':value['masters']['master0']['report']['nets'][0]['terminal_ids'][0]='pa_ch_99.Q.bn'
    if mutation=='duplicate_instance':value['instances'].append(value['instances'][0])
    with pytest.raises(ValueError):findings.from_routing_audit(value,source_ref='synthetic/audit.json')


def test_actual_checkpoint03_population_recovered_without_invented_extraction():
    root=Path(__file__).resolve().parents[4]
    path=root/'research/artifacts/rfic-rigorous-continuation-03-20261002/body-binding/geometry-01/geometry/routing-audit.json'
    if not path.exists():pytest.skip('Retained execution evidence not part of portable source')
    result=findings.from_routing_audit(json.loads(path.read_text(encoding='utf-8')),source_ref=str(path))
    assert result['counts']=={'open_logical_nets':19,'unresolved_device_accesses':10}
    assert result['scope']['component_ids']==['pa_ch_00','pc_ch_00']
    assert result['source_binding']['design_revision_id']=='rev_0008'
    assert result['relations']==[] and not result['physical_qualified']
    assert len(result['findings'])==29  # observations, not unique physical defects
