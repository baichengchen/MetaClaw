"""Source contract tests; no PCell generation or native extraction dispatch."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import process_repair


NAMES=['m_in_ref_ser','m_in_ref_sh','m_in_dly_ser','m_in_dly_sh',
       'm_out_ref_ser','m_out_ref_sh','m_out_dly_ser','m_out_dly_sh']


def manifest():
    terminals=[]
    for name in NAMES:
        for suffix,pin in [(name+'.G','g'),(name+'_gate.MINUS0','2')]:
            terminals.append({'id':'pc_ch_00.'+suffix,'layer':'Metal1',
                'circuit_binding':{'pin':pin,'net':'g_'+name}})
    return {'component_id':'pc_ch_00','devices':[{'id':'pc_ch_00.'+n} for n in NAMES],
        'gate_resistors':[{'id':'pc_ch_00.'+n+'_gate'} for n in NAMES],'terminals':terminals}


def test_exact_eight_output_to_gate_pairs_preserve_intended_net():
    value=manifest();before=deepcopy(value)
    pairs=process_repair.gate_pairs(value)
    assert len(pairs)==8 and value==before
    assert [p['terminal_ids'] for p in pairs]==[
        ['pc_ch_00.'+n+'_gate.MINUS0','pc_ch_00.'+n+'.G'] for n in NAMES]
    assert [p['net'] for p in pairs]==['g_'+n for n in NAMES]


@pytest.mark.parametrize('mutation',['net','layer','pin','duplicate','missing','device'])
def test_gate_pair_semantic_permutations_fail_closed(mutation):
    value=manifest()
    if mutation=='net':value['terminals'][0]['circuit_binding']['net']='SEL'
    if mutation=='layer':value['terminals'][0]['layer']='Metal2'
    if mutation=='pin':value['terminals'][1]['circuit_binding']['pin']='1'
    if mutation=='duplicate':value['terminals'].append(deepcopy(value['terminals'][0]))
    if mutation=='missing':value['terminals'].pop()
    if mutation=='device':value['devices'].pop()
    with pytest.raises(ValueError):process_repair.gate_pairs(value)


def test_manhattan_alternatives_preserve_exact_endpoints_no_zero_segments():
    paths=process_repair.gate_paths([1.,2.],[7.,8.],[0.,0.,10.,10.],.5)
    assert len(paths)==6
    for path in paths:
        assert path[0]==[1.,2.] and path[-1]==[7.,8.]
        assert all((a[0]==b[0]) != (a[1]==b[1]) for a,b in zip(path,path[1:]))


def test_collinear_paths_never_duplicate_vertices():
    paths=process_repair.gate_paths([1.,2.],[1.,8.],[0.,0.,10.,10.],.5)
    assert [[1.,2.],[1.,8.]] in paths
    assert all(a!=b for path in paths for a,b in zip(path,path[1:]))


def ownership_scene():
    return {'flattened_shapes':[{'id':'original_shape','cell_path':'phase:mos0','layer_id':'gds:19:0',
        'outer_um':[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],'holes_um':[],
        'instance_id':'pc_ch_00.mos0','ownership':'compact_intrinsic_plus_external_access_partition_pending',
        'external_em_included':False,'mapping':'exact_source_pcell'}]}


def test_gate_route_reopen_preserves_unpartitioned_parallel_access():
    before=ownership_scene();after=deepcopy(before)
    after['flattened_shapes'][0].update(id='renumbered',ownership='compact_model')
    after['flattened_shapes'][0]['outer_um'].reverse()
    new=deepcopy(after['flattened_shapes'][0]);new.update(id='new_route',cell_path='phase:gate_route',layer_id='gds:8:0')
    after['flattened_shapes'].append(new)
    process_repair.preserve_route_ownership(before,after,new_route_cell='gate_route',component_id='pc_ch_00')
    old,new=after['flattened_shapes']
    assert old['ownership']=='compact_intrinsic_plus_external_access_partition_pending'
    assert old['mapping']=='exact_source_pcell' and old['external_em_included'] is False
    assert new['ownership']=='passive_em_pending' and new['external_em_included'] is False


@pytest.mark.parametrize('mutation',['polygon','layer','occurrence','missing'])
def test_gate_route_cannot_relabel_changed_or_missing_original_shape(mutation):
    before=ownership_scene();after=deepcopy(before)
    if mutation=='polygon':after['flattened_shapes'][0]['outer_um'][0][0]=.005
    if mutation=='layer':after['flattened_shapes'][0]['layer_id']='gds:10:0'
    if mutation=='occurrence':after['flattened_shapes'][0]['cell_path']='phase:other_mos'
    if mutation=='missing':after['flattened_shapes']=[]
    with pytest.raises(ValueError):
        process_repair.preserve_route_ownership(before,after,new_route_cell='gate_route',component_id='pc_ch_00')
