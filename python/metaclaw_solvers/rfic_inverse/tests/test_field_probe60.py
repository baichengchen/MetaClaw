"""Geometry-only smooth-probe controls; no field data/native solver."""
from copy import deepcopy
import math
import pytest
from metaclaw_solvers.rfic_inverse import field_probe60 as f


def test_exact_mask_partition_preserves_unmasked_volume_and_holes():
    parts=f.subtract_boxes([[0,0,0,4,4,4]],[[1,1,1,3,3,3]])
    assert sum(math.prod(f._lengths(b)) for b in parts)==56
    assert all(not f._overlap(b,[1,1,1,3,3,3]) for b in parts)
    assert not f._covers([0,0,0,4,4,4],parts)


def test_deterministic_three_points_have_spacing_and_finite_volume_clearance():
    parts=[[0,0,0,2,2,2]];rows=f.select_three(parts,.1)
    assert [p for p,_ in rows]==[[1,1,1],[.5,1,1],[1.5,1,1]]
    assert all(f._covers(f._cube(p,.1),parts) for p,_ in rows)
    assert f.select_three(list(reversed(parts)),.1)==rows


def test_source_plane_is_not_a_smooth_probe_and_no_favorable_shift_occurs():
    sheet=[[1,0,0],[1,2,0],[1,2,2],[1,0,2]]
    assert f._near_sheet([1,1,1],sheet,.1)
    assert not f._near_sheet([1,3,1],sheet,.1)
    rows=f.select_three([[0,0,0,2,2,2]],.1,[sheet])
    assert len(rows)==2 and all(abs(p[0]-1)>.1 for p,_ in rows)


def test_coverage_refuses_a_cube_crossing_material_or_original_mask():
    assert not f._covers([.9,.2,.2,1.1,.8,.8],[[0,0,0,1,1,1]])
    assert f._covers([.9,.2,.2,1.1,.8,.8],[[0,0,0,1,1,1],[1,0,0,2,1,1]])


def test_policy_fraction_comes_from_actual_cap_feature_not_observed_fields():
    scene={'domain':{'bounds_um':[0,0,0,10,10,10]}}
    contract={'primitive_provenance':[{'bounds_um':[0,0,0,1,1,1]}],
      'independently_supplied_descriptor':{'source_scene':deepcopy(scene),
       'unique_caps':{'A':{'normal_axis':2,'corners_um':[[0,0,1],[.08,0,1],[.08,.4,1],[0,.4,1]]}},
       'display_masks':[{'device_id':'Q1','bounds_um':[4,4,4,6,6,6]}]}}
    p=f.policy(scene,contract)
    assert p['minimum_actual_feature_um']==.08 and p['interface_clearance_um']==.01
    assert p['probe_cube_half_width_um']==.0025
    assert p['field_relative_limit']==.1 and p['new_observation_convergence_threshold'] is None
    changed=deepcopy(scene);changed['domain']['bounds_um'][0]=-1
    with pytest.raises(ValueError,match='original descriptor'):f.policy(changed,contract)


def test_bounded_partition_and_absent_smooth_candidates_fail_without_expansion():
    with pytest.raises(MemoryError):f.subtract_boxes([[0,0,0,4,4,4]],[[1,1,1,3,3,3]],maximum=2)
    assert f.select_three([[0,0,0,.01,.01,.01]],.1)==[]
