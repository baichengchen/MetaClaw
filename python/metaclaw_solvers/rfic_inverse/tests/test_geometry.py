import pytest
from metaclaw_solvers.rfic_inverse.geometry import compile_candidate,resolve_seed,is_geometry_noop
from metaclaw_solvers.rfic_inverse.partition import native_spec,EM_PORT_NODES


def test_real_seed_and_parameter_edit_reaches_material_geometry():
    seed=resolve_seed();changed=compile_candidate({'base_width_um':.62})
    assert len(seed['layout']['flattened_shapes'])>1000
    assert any(i['cell_id'].startswith('npn13G2') for i in seed['layout']['instances'])
    assert is_geometry_noop(seed,compile_candidate())
    assert not is_geometry_noop(seed,changed)
    old={o['object_id']:o for o in seed['numerical_geometry']['conductors']}
    new={o['object_id']:o for o in changed['numerical_geometry']['conductors']}
    assert set(old)==set(new)
    assert [k for k in old if old[k]!=new[k]]==['BASE_ACCESS']
    assert old['BASE_CONTACT']==new['BASE_CONTACT']
    assert next(b['value'] for b in changed['dc_branches'] if b['id']=='R_BASE_ACCESS_0') == pytest.approx(
        next(b['value'] for b in seed['dc_branches'] if b['id']=='R_BASE_ACCESS_0')*.24/.62)
    assert not seed['qualification']['ready']


def test_actual_shared_return_and_via_are_preserved():
    seed=resolve_seed();spec=native_spec(seed['dc_branches'])
    assert len(spec['dc_branches'])==45
    assert sum(b['n']=='0' or b['p']=='0' for b in spec['dc_branches'])==1
    via=next(b for b in spec['dc_branches'] if b['id']=='R_TAP_STACK_gds_19_0')
    assert len(via['object_ids'])==4
    assert via['value']>0
    assert [p['id'] for p in seed['ports']]==list(EM_PORT_NODES)
    assert len(EM_PORT_NODES)==15


@pytest.mark.parametrize('edit',[{'base_width_um':.62},{'collector_width_um':.72}])
def test_seed_drc_report_is_not_inherited_by_parameter_edits(edit):
    seed=resolve_seed();candidate=compile_candidate(edit)
    assert seed['layout']['coverage']['drc']=='scoped_PDK_DRC_passed'
    assert seed['layout']['coverage']['drc_evidence']=='tmp/rfic-inverse/pdk-drc-03/result.yaml'
    for coverage in (candidate['layout']['coverage'],candidate['numerical_geometry']['coverage']):
        assert coverage['drc']=='not_checked_for_candidate'
        assert coverage['drc_evidence'] is None
    assert 'DRC v3 passed' not in candidate['qualification']['reason']
    assert not candidate['qualification']['ready']


def test_strict_recovery_lvs_status_is_bound_to_only_its_two_parameter_cases():
    for edit in ({},{'base_width_um':.62}):
        candidate=compile_candidate(edit)
        assert 'Strict official scoped LVS passed this exact parameter case' in candidate['qualification']['reason']
        assert not candidate['qualification']['ready']
    for edit in ({'base_width_um':1.},{'collector_width_um':.72}):
        assert 'no strict scoped LVS result' in compile_candidate(edit)['qualification']['reason']


@pytest.mark.parametrize('value',[{'base_width_um':0},{'base_width_um':float('nan')},
    {'base_width_um':.25},{'base_width_um':True},{'invented':1}])
def test_rejects_nonphysical_or_unregistered_edit(value):
    with pytest.raises(ValueError):compile_candidate(value)
