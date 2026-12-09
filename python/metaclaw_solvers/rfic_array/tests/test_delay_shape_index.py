"""Exact local-index regressions; no generation/native work is part of these."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import phase_delay_branch as subject


@pytest.fixture(autouse=True)
def api():pytest.importorskip('pya')


def shape(identity='a',*,x=0):
    return {'id':identity,'layer_id':'gds:10:0','outer_um':[[x,0],[x+4,0],[x+4,4],[x,4]],
        'holes_um':[[[x+1,1],[x+1,2],[x+2,2],[x+2,1]]],
        'cell_path':'one','instance_id':'pc.device','ownership':'compact_model','external_em_included':False}


def test_exact_ring_rotation_winding_and_hole_order():
    original=shape();original['holes_um'].append([[2.5,2.5],[2.5,3],[3,3],[3,2.5]])
    saved=deepcopy(original);saved['id']='renumbered'
    saved['outer_um']=list(reversed(saved['outer_um'][1:]+saved['outer_um'][:1]))
    saved['outer_um'].append(saved['outer_um'][0])
    saved['holes_um']=[list(reversed(h)) for h in reversed(saved['holes_um'])]
    index=subject._ShapeOccurrences([original],.005)
    assert index.resolve(saved) is original


@pytest.mark.parametrize('field,value',[
    ('layer_id','gds:30:0'),('cell_path','other'),('instance_id','pc.other'),
    ('ownership','passive_em'),('external_em_included',True),('holes_um',[])])
def test_exact_geometry_and_source_metadata_mutations_rejected(field,value):
    original=shape();saved=deepcopy(original);saved[field]=value
    with pytest.raises(ValueError,match='missing or ambiguous'):
        subject._ShapeOccurrences([original],.005).resolve(saved)


def test_duplicate_occurrences_are_not_collapsed_by_ids_or_polygons():
    original=shape();duplicate=deepcopy(original);duplicate['id']='different-gds-enumeration'
    with pytest.raises(ValueError,match='missing or ambiguous'):
        subject._ShapeOccurrences([original,duplicate],.005).resolve(original)
    assert subject._inventory([original,duplicate],.005)!=subject._inventory([original],.005)


def test_equal_geometry_different_owned_occurrence_remains_distinguishable():
    original=shape();other=deepcopy(original);other['instance_id']='other.device'
    assert subject._ShapeOccurrences([original,other],.005).resolve(original) is original


def test_provisional_addition_is_visible_and_duplicate_still_rejected():
    original=shape();added=shape('provisional',x=10);index=subject._ShapeOccurrences([original],.005)
    with pytest.raises(ValueError):index.resolve(added)
    index.extend([added]);assert index.resolve(added) is added
    index.extend([deepcopy(added)])
    with pytest.raises(ValueError):index.resolve(added)


def test_every_original_polygon_validated_even_if_never_looked_up():
    invalid=shape('unrelated',x=10);invalid['outer_um'][0][0]+=.001
    with pytest.raises(ValueError,match='precision'):
        subject._ShapeOccurrences([shape(),invalid],.005)


def test_fresh_call_observes_source_changes_without_cross_call_state():
    source=shape();assert subject._ShapeOccurrences([source],.005).resolve(source) is source
    saved=deepcopy(source);source['outer_um'][0][0]+=.005
    with pytest.raises(ValueError):subject._ShapeOccurrences([source],.005).resolve(saved)


def test_linear_scan_oracle_agrees_for_multiset_and_metadata_variants():
    population=[shape(str(i),x=i*10) for i in range(8)]
    population += [deepcopy(population[2])]
    index=subject._ShapeOccurrences(population,.005)
    queries=[*deepcopy(population),shape('missing',x=100)]
    queries.append({**deepcopy(population[0]),'ownership':'foreign'})
    for saved in queries:
        expected=[s for s in population if subject._same_shape(s,saved,.005)]
        if len(expected)==1:assert index.resolve(saved) is expected[0]
        else:
            with pytest.raises(ValueError):index.resolve(saved)


def test_resolver_does_not_recompare_unrelated_geometry(monkeypatch):
    population=[shape(str(i),x=i*10) for i in range(40)]
    index=subject._ShapeOccurrences(population,.005);actual=subject._same_shape;calls=[]
    def counted(a,b,dbu):calls.append(a['id']);return actual(a,b,dbu)
    monkeypatch.setattr(subject,'_same_shape',counted)
    assert index.resolve(deepcopy(population[19])) is population[19]
    assert calls==['19']


def test_later_mutation_creating_unindexed_ambiguity_is_rejected():
    original=shape();other=shape('other',x=10)
    index=subject._ShapeOccurrences([original,other],.005)
    assert index.resolve(deepcopy(original)) is original
    other['outer_um']=deepcopy(original['outer_um']);other['holes_um']=deepcopy(original['holes_um'])
    # The old bucket lookup alone cannot observe the newly moved occurrence.
    assert index.resolve(deepcopy(original)) is original
    with pytest.raises(ValueError,match='changed during validation'):index.verify_current()


@pytest.mark.parametrize('field,value',[
    ('cell_path','different'),('instance_id','foreign'),('ownership','passive_em'),
    ('external_em_included',True),('holes_um',[]),('layer_id','gds:30:0')])
def test_all_currentness_fields_guard_original_and_provisional(field,value):
    original=shape();added=shape('added',x=10)
    for target in (original,added):
        first,second=deepcopy(original),deepcopy(added)
        index=subject._ShapeOccurrences([first],.005);index.extend([second])
        mutated=first if target is original else second;mutated[field]=value
        with pytest.raises(ValueError,match='changed during validation'):index.verify_current()


def test_mutation_during_resolve_cannot_escape_final_guard(monkeypatch):
    original=shape();other=shape('other',x=10)
    index=subject._ShapeOccurrences([original,other],.005);actual=subject._same_shape
    def injected(a,b,dbu):
        matched=actual(a,b,dbu)
        other['outer_um']=deepcopy(original['outer_um']);other['holes_um']=deepcopy(original['holes_um'])
        return matched
    monkeypatch.setattr(subject,'_same_shape',injected)
    assert index.resolve(deepcopy(original)) is original
    with pytest.raises(ValueError,match='changed during validation'):index.verify_current()


def test_equivalent_representation_and_enumeration_change_remain_accepted():
    original=shape();index=subject._ShapeOccurrences([original],.005)
    original['id']='renumbered'
    original['outer_um']=original['outer_um'][1:]+original['outer_um'][:1]
    original['holes_um']=[list(reversed(h)) for h in original['holes_um']]
    index.verify_current()


@pytest.mark.parametrize('mutation',('append','remove','duplicate'))
def test_late_occurrence_population_change_is_rejected(mutation):
    population=[shape(),shape('other',x=10)]
    index=subject._ShapeOccurrences(population,.005)
    if mutation=='append':population.append(shape('foreign',x=20))
    elif mutation=='remove':population.pop()
    else:population.append(population[0])
    with pytest.raises(ValueError,match='population changed'):
        index.verify_current(population)


@pytest.fixture
def actual_frozen11():
    """Existing source-only fixture; no generation/extraction inside this test."""
    import json
    from pathlib import Path
    repository=Path(__file__).resolve().parents[4]
    pointer=repository/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual retained11 source unavailable')
    root=Path(pointer.read_text().strip())/'phase-delay-branch-positive-11'
    path=root/'process-geometry.json'
    if not path.is_file():pytest.skip('Actual retained11 source unavailable')
    candidate=json.loads(path.read_text());master=next(iter(candidate['masters'].values()))
    mf=deepcopy(master['manifest']);plan=deepcopy(mf.pop('delay_branch_routes')['plan'])
    base=subject._base_scene(master['scene'])
    return base,mf,plan,subject.process_stack.manifest(plan['pdk_source'])


def test_actual_frozen_validator_final_guard_rejects_screen_mutation(actual_frozen11,monkeypatch):
    base,mf,plan,stack=actual_frozen11;original_base=deepcopy(base)
    cls=subject._ShapeOccurrences;seen=[];actual=subject.plan_south_access;calls=[]
    class Captured(cls):
        def __init__(self,*args):super().__init__(*args);seen.append(self)
    monkeypatch.setattr(subject,'_ShapeOccurrences',Captured)
    def injected(*args,**kwargs):
        result=actual(*args,**kwargs);calls.append(True)
        if len(calls)==2:
            # After the final physical screen completed, mutate an original
            # occurrence that this last route does not resolve again.
            seen[-1].snapshots[0][0]['ownership']='injected_foreign_owner'
        return result
    monkeypatch.setattr(subject,'plan_south_access',injected)
    with pytest.raises(ValueError,match='changed during validation'):
        subject._validate_frozen_plan(plan,base,mf,stack)
    assert len(calls)==2
    assert base==original_base # component occurrence copies, not retained scene


@pytest.mark.parametrize('change',('port','unrelated_polygon','operation_duplicate'))
def test_actual_frozen_source_and_multiset_mutations_remain_rejected(actual_frozen11,change):
    base,mf,plan,stack=actual_frozen11
    if change=='port':mf['ports'][0]['reference_plane']['normal']=[1.,0.,0.]
    elif change=='unrelated_polygon':base['flattened_shapes'][0]['outer_um'][0][0]+=.001
    else:plan['operations'][0]['shapes'].append(deepcopy(plan['operations'][0]['shapes'][0]))
    with pytest.raises(ValueError):subject._validate_frozen_plan(plan,base,mf,stack)


@pytest.mark.parametrize('control',subject.CONTROLS)
def test_actual_controls_still_derive_from_identical_complete_plan(actual_frozen11,control):
    base,mf,plan,stack=actual_frozen11;before=deepcopy(plan)
    result=subject.controlled_shapes(plan,control)
    assert plan==before and result['control']==control
    changed=[a['id'] for a,b in zip(plan['operations'],result['operations']) if a['shapes']!=b['shapes']]
    assert len(changed)==(0 if control is None else 1)
    if control is not None:assert changed==[result['defect']['operation']]
