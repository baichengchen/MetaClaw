"""Independent fixed-placement screens and actual bounded process source."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject

REPO=Path(__file__).resolve().parents[4]
PDK=REPO/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def test_fixed_original_requires_rotation_and_exact_hole_geometry_is_preserved():
    import pya
    original=pya.Region(pya.Box(0,0,300,100));before=original.dup()
    spiral=pya.Region(pya.Box(-10,0,10,45))
    parts={'stage1':spiral,'stage2':spiral.dup()}
    blocked=subject.place_fixed(original,parts,width=300,height=135,gap=10,allow_rotate=False)
    assert blocked['status']=='blocked_no_fit' and blocked['diagnostics']
    fit=subject.place_fixed(original,parts,width=300,height=135,gap=10,allow_rotate=True)
    assert fit['status']=='placed_unrouted_bias_feeds'
    assert all(p['rotation_deg']==90 for p in fit['placements'].values())
    assert (original^before).is_empty()
    occupied=original
    for key,move in fit['placements'].items():
        transformed=parts[key].transformed(pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu']))
        assert (transformed&occupied.sized(10)).is_empty()
        assert (transformed-pya.Region(pya.Box(0,0,300,135))).is_empty()
        occupied+=transformed


def test_actual_polygon_overlap_not_bbox_or_anchor_acceptance():
    import pya
    original=pya.Region(pya.Box(0,0,100,100));original-=pya.Region(pya.Box(20,20,80,80))
    # This entire plate crosses actual original material despite its center
    # falling inside the source hole. No point-only or bbox-center admission.
    result=subject.place_fixed(original,{'too_large':pya.Region(pya.Box(0,0,90,90))},width=100,height=100,gap=0)
    assert result['status']=='blocked_no_fit'
    assert result['diagnostics'][0]['retained_obstructions']


def test_configuration_polygon_finds_true_hole_fit_missed_by_every_bbox_candidate():
    import pya
    original=pya.Region(pya.Box(0,0,100,100))-pya.Region(pya.Box(35,35,65,65))
    part=pya.Region(pya.Box(0,0,20,20));before=original.dup()
    # Original merged polygon bbox is0..100. Old bbox-only catalogue tests
    # corners(0|80,0|80), each physically colliding, and misses the real hole.
    assert all(not (part.transformed(pya.Trans(x,y))&original).is_empty() for x in (0,80) for y in (0,80))
    actual=subject.place_fixed(original,{'coil':part},width=100,height=100,gap=2)
    assert actual['status']=='placed_unrouted_bias_feeds'
    move=actual['placements']['coil'];placed=part.transformed(pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu']))
    assert (placed-original).area()==placed.area() and (placed&original.sized(2)).is_empty()
    assert (placed-pya.Region(pya.Box(0,0,100,100))).is_empty()
    assert (original^before).is_empty() and sum(row['polygon_candidates'] for row in actual['search'])>0


def test_recognition_or_domain_masks_are_not_silently_omitted_to_fit():
    import pya
    conductor=pya.Region(pya.Box(0,0,100,100))-pya.Region(pya.Box(35,35,65,65))
    domain_marker=pya.Region(pya.Box(0,0,100,100));part=pya.Region(pya.Box(0,0,20,20))
    assert subject.place_fixed(conductor,{'coil':part},width=100,height=100,gap=2)['status']=='placed_unrouted_bias_feeds'
    complete=subject.place_fixed((conductor+domain_marker).merged(),{'coil':part},width=100,height=100,gap=2)
    assert complete['status']=='blocked_no_fit'
    assert complete['diagnostics'][0]['retained_obstructions']


def test_candidate_discovery_never_bypasses_exact_full_polygon_acceptance(monkeypatch):
    import pya
    original=pya.Region(pya.Box(10,10,90,90));part=pya.Region(pya.Box(0,0,20,20))
    monkeypatch.setattr(subject,'_translation_candidates',lambda *a,**k:([(20,20),(-100,-100)],{'bbox_candidates':0,'polygon_candidates':2}))
    result=subject.place_fixed(original,{'coil':part},width=100,height=100,gap=2)
    assert result['status']=='blocked_no_fit' and not result['placements']


def test_layer_provenance_uses_actual_masks_and_never_grants_overlap():
    import pya
    stack={'layer_purposes':{'Metal1.drawing':[8,0],'IND.drawing':[27,0],'PWell.block':[46,21]},
        'layers':[{'gds_layer':8,'datatype':0,'role':'conductor'}],'layer_purpose_source':'source.lyp'}
    originals={(8,0):pya.Region(pya.Box(0,0,10,10)),(46,21):pya.Region(pya.Box(5,5,20,20))}
    parts={(27,0):pya.Region(pya.Box(0,0,12,12))}
    report=subject.collision_provenance(originals,parts,rotation_deg=0,translation_dbu=[0,0],gap=2,stack=stack)
    assert len(report['collisions'])==2 and report['additional_design_gap_dbu']==2
    assert {row['occupied_mask']['role'] for row in report['collisions']}=={'process_conductor','semiconductor_domain_mask'}
    assert all(row['candidate_mask']['role']=='device_recognition_mask' and row['requires_unestablished_overlap_permission'] for row in report['collisions'])
    assert all(row['candidate_mask']['overlap_permission']=='NOT_ESTABLISHED' for row in report['collisions'])
    assert not report['process_rule_pass'] and report['semiconductor_domain_status']=='NOT_VERIFIED'


def test_actual337_fixed_source_search_preserves_all_masks_gap_and_reservation():
    """Read retained GDS only; no PCell regeneration/native query in this case."""
    import pya
    from metaclaw_core import yaml_io
    captured=REPO/'tmp/rfic-codesign08/pytest-software-337/actual_bias_feeds0/candidate'
    record=yaml_io.read_yaml(captured/'bias-feed.yaml',max_bytes=32*1024**2)
    assert record['placement']['status']=='blocked_no_fit'
    source=pya.Layout();source.read(record['input_gds']);top=source.cell(subject.base.source.TOP)
    primitives=pya.Layout();primitives.read(str(captured/'bias-feed-primitives.gds'))
    assert source.dbu==primitives.dbu==.005
    original=subject._region(source,top);parts={identity:subject._region(primitives,primitives.cell(identity)) for identity in subject.IDS}
    assert [parts['LS1_L8'].bbox().left,parts['LS1_L8'].bbox().bottom,parts['LS1_L8'].bbox().right,parts['LS1_L8'].bbox().top]==[-7950,-200,7950,15900]
    old=original.dup();snapshots={key:region.dup() for key,region in parts.items()}
    actual=subject.place_fixed(original,parts,width=60000,height=30000,gap=4000)
    assert (original^old).is_empty() and all((parts[key]^snapshots[key]).is_empty() for key in parts)
    assert actual['search'] and all('polygon_candidates' in row for row in actual['search'])
    occupied=old
    for identity,move in actual['placements'].items():
        placed=parts[identity].transformed(pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu']))
        assert (placed-pya.Region(pya.Box(0,0,60000,30000))).is_empty()
        assert (placed&occupied.sized(4000)).is_empty();occupied=(occupied+placed).merged()
    assert actual['status'] in ('placed_unrouted_bias_feeds','blocked_no_fit')
    if actual['status']=='blocked_no_fit':assert actual['diagnostics'] and 'not global infeasibility' in actual['diagnostics'][0]['scope']


@pytest.mark.parametrize('diameter',[True,float('nan'),float('inf'),1.,1001.,15.485])
def test_no_silent_source_resize_or_out_of_range_diameter(diameter):
    with pytest.raises(ValueError):subject.recipe(PDK,diameter_um=diameter)


def test_actual_minimum_source_coil_is_not_one_microhenry_or_admitted_model():
    recipe=subject.recipe(PDK)
    assert recipe['diameter_um']==15.48 and recipe['turns']==1
    assert recipe['parameters']['w']=='2u' and recipe['parameters']['s']=='2.1u'
    assert recipe['estimate_H']>0 and recipe['estimate_H']!=1e-6 and recipe['estimate_ohm']>0
    assert recipe['compact_model'] is None and recipe['extracted_model'] is None
    inventory=subject.model_inventory(PDK)
    assert inventory['files'] and inventory['admitted_circuit_model'] is None
    assert inventory['gate'] in ('NO_ADMITTED_SPIRAL_CIRCUIT_MODEL','FOUND_MODEL_REQUIRES_DOMAIN_AND_OWNERSHIP_ADMISSION')


def test_two_distinct_internal_bias_boundaries_never_become_external_ideal_sources():
    leaves=[dict(id=f'LS{s}_L8',terminals=[f'S{s}_VCC',f'S{s}_COLLECTOR'],source_tail=['1e-6'],ownership='unextracted_circuit_fixture') for s in (1,2)]
    original={'topology':{'leaves':leaves}};recipes={i:{'generator':'source_only'} for i in subject.IDS}
    pins=[{'id':f'pa_ch_00.{i}.{t}'} for i in subject.IDS for t in ('LA','LB')]
    result=subject.circuit_interfaces(original,recipes,pins)
    assert all(r['finite_source_available'] and r['extracted_impedance'] is None and not r['historical_1uH_equivalence'] for r in result)
    assert result[0]['intended_nodes']==['S1_VCC','S1_COLLECTOR'] and result[1]['intended_nodes']==['S2_VCC','S2_COLLECTOR']
    with pytest.raises(ValueError,match='MISSING_EXTRACTED'):subject.lower_circuit({'schema':subject.SCHEMA})
    changed=deepcopy(original);changed['topology']['leaves'][1]['terminals'][1]='S1_COLLECTOR'
    with pytest.raises(ValueError,match='Exact original'):subject.circuit_interfaces(changed,recipes,pins)


@pytest.fixture(scope='module')
def actual_candidate(tmp_path_factory):
    task=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    out=tmp_path_factory.mktemp('actual_bias_feeds')/'candidate'
    value=subject.build(task/'pa-two-stage-layout-01',task/'pa-two-stage-native-readback-02',out,
        pdk_source=PDK,artifact_id='pa_bias_feed_fixture',diameters_um=(None,None))
    return out,value


def test_actual_both_spirals_generated_with_measured_fit_or_precise_obstruction(actual_candidate):
    out,record=actual_candidate
    assert (out/'bias-feed-primitives.gds').is_file()
    assert record['reservation_size_dbu']==[60000,30000] and len(record['primitives'])==2
    assert record['stage_count']==2 and record['parent_transform'] is None and not record['canonical_parent_fit']
    assert record['circuit_lowering']=='BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE'
    assert record['placement_policy']['overlap_exemptions']==[] and not record['placement_policy']['design_gap_is_process_rule']
    if record['physical_candidate_fit']:
        assert (out/'bias-feed-parent.gds').is_file() and len(record['terminals'])==4
        subject._verify_gds(record['input_gds'],out/'bias-feed-parent.gds',record)
    else:
        assert not (out/'bias-feed-parent.gds').exists() and record['placement']['diagnostics']
        assert record['placement']['diagnostics'][0]['layer_provenance_samples']
        assert record['terminals']==[]


def test_actual_existing_mask_mutation_rejected_if_candidate_fit(actual_candidate,tmp_path):
    import pya
    out,record=actual_candidate
    if not record['physical_candidate_fit']:
        # Failure is a measured source placement result, not a skipped test or
        # evidence that any parent was built. Unplaced lowering remains closed.
        with pytest.raises(ValueError,match='MISSING_EXTRACTED'):subject.lower_circuit(record)
        return
    changed=tmp_path/'mutated.gds';layout=pya.Layout();layout.read(str(out/'bias-feed-parent.gds'))
    layout.cell('XS1_R1').shapes(layout.layer(8,0)).insert(pya.Box(-999,-999,-998,-998));layout.write(str(changed))
    with pytest.raises(ValueError):subject._verify_gds(record['input_gds'],changed,record)
