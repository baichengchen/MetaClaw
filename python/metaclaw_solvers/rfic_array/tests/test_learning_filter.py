"""Structural software checks; PCell test is not native extraction or RF proof."""
from copy import deepcopy
import math
import json
import pytest
from metaclaw_solvers.rfic_array import learning_filter as filt


def seed():
    parts=[{'id':'L1','kind':'L','value':50/(2*3.141592653589793*60e9)},
           {'id':'C1','kind':'C','value':2/(50*2*3.141592653589793*60e9)},
           {'id':'L2','kind':'L','value':50/(2*3.141592653589793*60e9)}]
    return {'schema':'metahz.learning-physical-seed/1','physical_qualified':False,
        'process_binding':None,'circuit':{'parts':parts,'rs':50,'rl':50,'fRefHz':60e9,
            'sections':[{'id':'s'+str(i),'placement':'shunt' if i==1 else 'series',
                'topology':'single','parts':[p]} for i,p in enumerate(parts)]},
        'targets':[{'component_id':p['id'],'kind':p['kind'],'requested_value':p['value'],
                    'unit':'H' if p['kind']=='L' else 'F'} for p in parts]}


def test_declared_three_element_graph_has_explicit_return_and_distinct_ports():
    graph=filt.connectivity(seed())
    assert [(p['component_id'],p['p'],p['n']) for p in graph['components']]==[
        ('L1','n0','n1'),('C1','n1','RETURN'),('L2','n1','n2')]
    assert graph['input_net']!=graph['output_net'] and graph['physical_qualified'] is False


def test_unequal_even_order_termination_is_preserved_not_resynthesized():
    value=seed();value['circuit']['parts'].pop();value['circuit']['sections'].pop();value['targets'].pop()
    value['circuit']['rl']=97.623
    graph=filt.connectivity(value)
    assert graph['source_resistance_ohm']==50 and graph['load_resistance_ohm']==97.623
    with pytest.raises(ValueError,match='series-L/shunt-C/series-L'):filt._lp3(graph)


@pytest.mark.parametrize('bad',[True,0,-1,float('nan'),float('inf')])
def test_invalid_value_rejected_before_pcell_generation(bad):
    value=seed();value['circuit']['parts'][0]['value']=bad
    value['targets'][0]['requested_value']=bad
    with pytest.raises(ValueError,match='Positive finite'):filt.connectivity(value)


def test_target_and_section_changes_fail_closed():
    value=seed();value['targets'][0]['requested_value']*=2
    with pytest.raises(ValueError,match='targets differ'):filt.connectivity(value)
    value=seed();value['circuit']['sections'][2]['parts']=[deepcopy(value['circuit']['parts'][0])]
    with pytest.raises(ValueError,match='duplicated or changed'):filt.connectivity(value)


def test_half_grid_source_pin_keeps_original_geometry_but_uses_interior_grid_contact():
    pin={'polygon_um':[[0,0],[8.345,0],[8.345,8.345],[0,8.345]],'anchor_um':[4.1725,4.1725]}
    original=deepcopy(pin);point=filt.routing_anchor(pin,.005)
    assert point==[4.17,4.17] and pin==original
    assert all(0<x<8.345 for x in point)


def test_no_routing_point_means_no_invented_contact():
    pin={'polygon_um':[[0,0],[.005,0],[.005,.005],[0,.005]]}
    with pytest.raises(ValueError,match='no interior'):filt.routing_anchor(pin,.005)


@pytest.mark.parametrize('families',[{'cap_cmim':{}},{'inductor':{}}])
def test_native_preparation_requires_both_admitted_families_before_regeneration(tmp_path,monkeypatch,families):
    """Synthetic profile boundary: no PDK generation or native process."""
    from metaclaw_solvers.rfic_array import extraction_profile
    monkeypatch.setattr(extraction_profile,'validate_profile',lambda p:p)
    def unexpected(*args,**kwargs):raise AssertionError('Must reject family gap before regeneration')
    monkeypatch.setattr(filt,'validate_source',unexpected)
    with pytest.raises(ValueError,match='cap_cmim and inductor'):
        filt.prepare_native(tmp_path,profile={'families':families},destination=tmp_path/'job',validated_seed=seed())
    assert not (tmp_path/'job').exists()


def test_actual_generated_lp3_masks_and_finite_return_contacts(tmp_path):
    """Explicit owned-software preparation only; never starts LVS/DRC/RF."""
    pytest.importorskip('pya');pytest.importorskip('cni.dlo')
    from metaclaw_solvers.rfic_array.tests.test_learning_passive import SOURCE,seed as canonical_seed
    if not SOURCE.is_dir():pytest.skip('Retained local PDK required')
    value=canonical_seed(tmp_path)
    binding=dict(project_id='filter_project',design_id='filter_design',design_revision_id='rev_filter',
        architecture='monolithic_on_die',job_id='filter_geometry',artifact_id='filter_geometry',component_id='lp3')
    result=filt.build(value,tmp_path/'physical',pdk_source=SOURCE,design_binding=binding)
    assert [p['pcell'] for p in result['components']]==['inductor2','cmim','inductor2']
    assert result['graph']['reference_frequency_hz']==value['circuit']['fRefHz']
    assert math.isclose(result['graph']['reference_frequency_hz'],60e9,rel_tol=1e-15,abs_tol=0)
    assert result['source_expectation']['count']==3
    assert result['native_status']=='NOT_EXECUTED' and result['physical_qualified'] is False
    assert result['electrical_netlist_executable'] is False
    assert result['routes']['via_count']==1
    terminal_ids={p['id'] for p in result['scene']['terminals']}
    for role in ('input','output'):
        port=result['external_ports'][role]
        assert port['signal_terminal_id'] in terminal_ids
        assert port['reference_terminal_id'] in terminal_ids
        assert port['signal_terminal_id']!=port['reference_terminal_id']
    for part in result['components']:
        if part['kind']=='L':
            assert part['electrical_model']['name'] is None
            assert part['electrical_model']['Q'] is None
            assert part['sizing']['estimate_H']>0
    assert (tmp_path/'physical/geometry.gds').stat().st_size>0
    assert 'Structural intent only' in (tmp_path/'physical/intended.cir').read_text()
    assert filt.validate_source(tmp_path/'physical',validated_seed=value,pdk_source=SOURCE)==result
    changed=deepcopy(result);changed['source_expectation']['devices'][0]['expected_native_parameters']['d']='99'
    (tmp_path/'physical/filter.json').write_text(json.dumps(changed),encoding='utf-8')
    with pytest.raises(ValueError,match='parameters/pins/expectation differ'):
        filt.validate_source(tmp_path/'physical',validated_seed=value,pdk_source=SOURCE)
