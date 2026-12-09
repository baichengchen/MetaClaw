from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_solvers.rfic_array import component_mapping as mapping
from metaclaw_solvers.rfic_array.records import Blocked


def bound(kind):
    p=rfdesign.create_project()
    master='master_amplifier_placeholder' if kind=='amplifier' else 'master_phase_cell_placeholder'
    out=rfdesign.apply_transaction(p,{'expected_revision_id':p['revision']['design_revision_id'],
        'idempotency_key':'bind_'+kind,'operations':[{'op':'bind_component_model','entity_id':master,
        'model_variant':'ihp_sg13g2_compact_fixture'}]})
    assert out['status']=='applied'
    return out['project']


def test_development_footprints_never_become_native_values():
    with pytest.raises(Blocked): mapping.native_request(rfdesign.create_project(),'pa_ch_00',[60e9])


def test_instance_edit_converts_farad_and_preserves_neighbor():
    p=bound('amplifier')
    request=mapping.candidate_transaction(p,'pa_ch_05',{'cq_ff':45.},idempotency_key='cq45')
    out=rfdesign.apply_transaction(p,request)
    assert out['status']=='applied'
    changed=mapping.native_request(out['project'],'pa_ch_05',[59e9,60e9,61e9])
    neighbor=mapping.native_request(out['project'],'pa_ch_06',[59e9,60e9,61e9])
    assert changed['parameters']['cq_ff']==pytest.approx(45.)
    assert neighbor['parameters']['cq_ff']==pytest.approx(40.)
    assert changed['component_id']=='pa_ch_05'
    assert changed['design_revision_id']==out['project']['revision']['design_revision_id']


def test_actual_switch_geometry_and_operating_state_mapping():
    p=bound('phase_cell')
    a=mapping.native_request(p,'pc_ch_15',[59e9,60e9,61e9],state=0)
    b=mapping.native_request(p,'pc_ch_15',[59e9,60e9,61e9],state=1)
    assert a['parameters']==b['parameters']
    assert a['parameters']['series_width_um']==pytest.approx(40.)
    assert a['parameters']['series_fingers']==8
    plan=mapping.iteration_plan(p,'pc_ch_15',[{'series_width_um':20.},{'series_width_um':40.}],[60e9])
    assert plan['native_attempt_ceiling']==4 and plan['fresh_budget_required']
