"""Independent placement defects; no PCell generation or native execution."""
from copy import deepcopy
import pytest

from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject


@pytest.mark.parametrize('angle', [180, 270])
def test_asymmetric_source_cavity_requires_previously_omitted_orientation(angle):
    import pya
    # Unequal arms make opposite orientations physically different. A two-DBU
    # cavity margin provides a finite feasible region, not a point-only fit.
    part = pya.Region(pya.Polygon([pya.Point(x, y) for x, y in
        [(0, 0), (50, 0), (50, 10), (10, 10), (10, 40), (0, 40)]]))
    desired = pya.Trans(angle//90, False, 65, 70)
    cavity = part.transformed(desired).sized(2)
    extent = pya.Region(pya.Box(0, 0, 120, 120))
    original = extent-cavity
    old_original, old_part = original.dup(), part.dup()

    fixed = subject.place_fixed(original, {'coil': part}, width=120, height=120,
                                gap=0, allow_rotate=False, policy_version=subject.PLACEMENT_POLICY)
    assert fixed['status'] == 'blocked_no_fit'
    actual = subject.place_fixed(original, {'coil': part}, width=120, height=120,
                                 gap=0, allow_rotate=True, policy_version=subject.PLACEMENT_POLICY)
    assert actual['status'] == 'placed_unrouted_bias_feeds'
    move = actual['placements']['coil']
    assert move['rotation_deg'] == angle and move['mirror'] is False
    placed = part.transformed(pya.Trans(angle//90, False, *move['translation_dbu']))
    assert (placed & original).is_empty() and (placed-extent).is_empty()
    assert (placed-cavity).is_empty()
    assert (original ^ old_original).is_empty() and (part ^ old_part).is_empty()
    assert actual['process_rules_verified'] is False


@pytest.fixture
def independently_blocked_catalogue(monkeypatch):
    import pya
    original = pya.Region(pya.Box(0, 0, 100, 50))
    part = pya.Region(pya.Box(0, 0, 10, 10))
    def catalogue(occupied, rotated, **kwargs):
        box = rotated.bbox()
        # All candidates really collide. The first40 overlap100DBU squared;
        # the final candidate overlaps10. No mocked acceptance or area values.
        origins = [(x, 0) for x in range(40)]+[(99, 0)]
        points = [(x-box.left, y-box.bottom) for x, y in origins]
        return points, dict(bbox_candidates=len(points), polygon_candidates=0,
                            scope='independent fixed candidate catalogue')
    monkeypatch.setattr(subject, '_translation_candidates', catalogue)
    before = original.dup()
    actual = subject.place_fixed(original, {'coil': part}, width=200, height=100,
                                 gap=0, allow_rotate=True, policy_version=subject.PLACEMENT_POLICY)
    assert actual['status'] == 'blocked_no_fit' and actual['placements'] == {}
    assert (original ^ before).is_empty()
    return actual


def test_obstruction_evidence_includes_every_attempted_orientation(independently_blocked_catalogue):
    actual = independently_blocked_catalogue
    obstructions = actual['diagnostics'][0]['retained_obstructions']
    assert len(obstructions) <= 32
    assert {row['rotation_deg'] for row in actual['search']} == {0, 90, 180, 270}
    assert {row['rotation_deg'] for row in obstructions} == {0, 90, 180, 270}


def test_obstruction_evidence_retains_late_minimum_not_first_candidates(independently_blocked_catalogue):
    obstructions = independently_blocked_catalogue['diagnostics'][0]['retained_obstructions']
    for angle in (0, 90, 180, 270):
        areas = [row['overlap_area_dbu2'] for row in obstructions if row['rotation_deg'] == angle]
        assert areas and min(areas) == 10


def retained_native_record():
    return dict(schema=subject.SCHEMA,version=subject.NATIVE_VERSION,
        placement={},source_options=dict(diameters_um=[None,None],gap_um=5.,allow_rotate=True),
        parent_source=None,omitted_marker_stage=None,expected_recognized_device_count=12,
        physical_qualified=False,rf_qualified=False,adopted=False,body_access_qualified=False,
        supply_interfaces_connected=False,collector_interfaces_connected=False,
        pdk_source='unused',artifact_id='independent_policy_record')


def test_absent_policy_replays_exact_legacy_two_angles_and_first32(independently_blocked_catalogue):
    import pya
    record=retained_native_record();before=deepcopy(record)
    options=subject._native_options(record)
    assert options['placement_policy_version']==subject.LEGACY_PLACEMENT_POLICY and record==before
    actual=subject.place_fixed(pya.Region(pya.Box(0,0,100,50)),{'coil':pya.Region(pya.Box(0,0,10,10))},
        width=200,height=100,gap=0,policy_version=options['placement_policy_version'])
    assert actual==dict(status='blocked_no_fit',placements={},diagnostics=[dict(
        code='NO_NONOVERLAPPING_FIXED_SOURCE_PLACEMENT',device_id='coil',
        unrotated_source_bounds_dbu=[0,0,10,10],reservation_size_dbu=[200,100],
        retained_obstructions=[dict(rotation_deg=0,translation_dbu=[x,0],overlap_area_dbu2=100) for x in range(32)],
        scope='finite tested0/90degree bbox+polygon-configuration catalogue with full all-mask overlap; not global infeasibility')],
        search=[dict(device_id='coil',rotation_deg=angle,bbox_candidates=41,polygon_candidates=0,
                     scope='independent fixed candidate catalogue') for angle in (0,90)])


def test_explicit_current_policy_propagates_without_circuit_version_change():
    record=retained_native_record();record['placement']['policy_version']=subject.PLACEMENT_POLICY
    before=deepcopy(record);options=subject._native_options(record)
    assert options['placement_policy_version']==subject.PLACEMENT_POLICY
    assert record==before and record['version']=='source-spiral-bias-feed-native-bound-20261005-v2'


def test_legacy_recognition_only_options_do_not_claim_full_placement():
    record=retained_native_record();del record['placement']
    assert subject._native_options(record)['placement_policy_version']==subject.LEGACY_PLACEMENT_POLICY
    assert 'placement' not in record


@pytest.mark.parametrize('policy',[None,False,0,'unknown_future_policy',subject.LEGACY_PLACEMENT_POLICY])
def test_present_null_unknown_or_explicit_legacy_policy_is_not_historical_absence(policy):
    record=retained_native_record();record['placement']['policy_version']=policy
    with pytest.raises(ValueError,match='placement policy'):
        subject._native_options(record)


@pytest.mark.parametrize('policy',[None,False,0,'unknown_future_policy'])
def test_geometry_search_rejects_unknown_policy_before_regions(policy):
    with pytest.raises(ValueError,match='placement policy'):
        subject.place_fixed(None,{},width=1,height=1,gap=0,policy_version=policy)


@pytest.mark.parametrize('kind',['historical','native','matching'])
def test_source_builders_choose_explicit_current_or_historical_policy(monkeypatch,kind):
    captured=[]
    class StopBeforeGeometry(Exception):pass
    def boundary(*args,placement_policy_version=subject.LEGACY_PLACEMENT_POLICY,**kwargs):
        captured.append(placement_policy_version);raise StopBeforeGeometry
    monkeypatch.setattr(subject,'_inputs',boundary)
    kwargs=dict(pdk_source='unused',artifact_id='independent_source_policy')
    function={'historical':subject.build,'native':subject.build_native_source,'matching':subject.build_matching_source}[kind]
    if kind=='matching':kwargs.update(matching_root='unused',matching_readback_root='unused')
    with pytest.raises(StopBeforeGeometry):function('unused','unused','unused',**kwargs)
    assert captured==[subject.LEGACY_PLACEMENT_POLICY if kind=='historical' else subject.PLACEMENT_POLICY]


@pytest.mark.parametrize('caller',['selected_matching','output_assembly'])
def test_unversioned_existing_capacitor_caller_preserves_exact_legacy_record(monkeypatch,caller):
    """Shared boundary used by both retained capacitor producers, no ancestry job."""
    import pya
    from metaclaw_solvers.rfic_array import amplifier_matching_layout as matching
    from metaclaw_solvers.rfic_array import amplifier_output_assembly as assembly
    placement=matching.assembly.placement if caller=='selected_matching' else assembly.placement
    cell=assembly.output.CELL
    original=pya.Region(pya.Box(0,0,20,20));capacitor=pya.Region(pya.Box(0,0,10,10))
    before=original.dup();cap_before=capacitor.dup()
    # Discovery is controlled to isolate the persisted record compatibility:
    # first site really collides, second is exactly5DBU from the original.
    def two_sites(*args,**kwargs):
        return [(0,0),(25,0)],dict(bbox_candidates=2,polygon_candidates=0,
            scope='independently listed capacitor placement candidates')
    monkeypatch.setattr(placement,'_translation_candidates',two_sites)
    # These producers historically call without any policy_version argument.
    actual=placement.place_fixed(original,{cell:capacitor},width=60,height=40,gap=5,allow_rotate=False)
    expected=dict(status='placed_unrouted_bias_feeds',placements={cell:dict(rotation_deg=0,mirror=False,translation_dbu=[25,0])},
        diagnostics=[],search=[dict(device_id=cell,rotation_deg=0,bbox_candidates=2,polygon_candidates=0,
            scope='independently listed capacitor placement candidates')],
        screen='exact full source masks and holes; no original movement; conservative all-layer exclusion',
        gap_dbu=5,process_rules_verified=False)
    assert actual==expected
    assert (original^before).is_empty() and (capacitor^cap_before).is_empty()
    placed=capacitor.transformed(pya.Trans(25,0))
    assert (placed&original.sized(5)).is_empty()
