"""Independent geometry/material controls; no native evidence is manufactured."""
from copy import deepcopy
import itertools
import math

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.bulk_calibration60 import prospective_descriptor, surface_quadrature
from metaclaw_solvers.rfic_inverse.contract60 import validate_native_inputs, validate_scene, _box_overlap_volume
from metaclaw_solvers.rfic_inverse.design60 import compile_unique_candidate60
from metaclaw_solvers.rfic_inverse.hfss60 import build_hfss_request, independent_geometry_manifest
from metaclaw_solvers.rfic_inverse.interface60 import (
    compile_electrode_control,validate_electrode_control,compile_parent_ownership,validate_parent_ownership,
)
from metaclaw_solvers.rfic_inverse.pngf60 import GridPolicy, lower_scene

STAMP="2026-09-25T08:00:00.000+00:00"


def bounds(body):
    xy=np.array(body['outer_um'])
    return [*xy.min(axis=0),body['z_min_um'],*xy.max(axis=0),body['z_min_um']+body['thickness_um']]


def test_executable_control_has_three_separate_cuts_and_no_compact_scene_substitution():
    record=compile_electrode_control(created_at=STAMP)
    assert validate_electrode_control(record)==record
    scene=record['scene']; validate_native_inputs(scene,purpose='qualification')
    assert len({p['positive_node'] for p in scene['ports']})==3
    assert len({p['negative_node'] for p in scene['ports']})==3
    assert scene['partition']['devices']==[] and 'bn' not in scene['partition']
    assert record['original_amplifier_modified'] is False and record['eligible_for_amplifier'] is False
    assert record['exterior_boundary']['current_air_padding_um']>=299792458./58e9/4*1e6
    assert len(scene['numerical_geometry']['conductors'])==7
    for purpose in ('search','verification'):
        fake=deepcopy(scene)
        fake['qualification']=dict(status='qualified',candidate_id=fake['candidate_id'],evidence=['caller passed'],blockers=[])
        for port in fake['ports']:port['qualification']=dict(status='passed',candidate_id=fake['candidate_id'],evidence=['caller passed'])
        with pytest.raises(ValueError,match='cannot enter'):validate_native_inputs(fake,purpose=purpose)


def test_materials_partition_once_and_preserve_exact_analytic_volume():
    for halo,depth in itertools.product((0.,.5,1.),(.5,1.,2.)):
        scene=compile_electrode_control(created_at=STAMP,halo_um=halo,depth_um=depth)['scene']
        metals=scene['numerical_geometry']['conductors']; epi=scene['numerical_geometry']['background_volumes']
        all_bodies=metals+epi
        for i,body in enumerate(all_bodies):
            assert not any(_box_overlap_volume(other,bounds(body))>1e-10 for other in all_bodies[:i])
        volume=lambda b:np.prod(np.array(bounds(b))[3:]-np.array(bounds(b))[:3])
        expected_metal=(28.+3*((4+2*halo)**2+2*(3-halo)))*depth
        assert sum(volume(b) for b in metals)==pytest.approx(expected_metal)
        assert sum(volume(b) for b in all_bodies)==pytest.approx(30*15*3.75)
        assert all(b['relative_permittivity']==11.9 and b['conductivity_S_m']==5. for b in epi)


def test_control_flux_surfaces_are_closed_split_and_cut_real_feed_not_impressed_sheet():
    record=compile_electrode_control(created_at=STAMP)
    for index,obs in enumerate(record['observations']):
        surface=obs['control_surface']; quad=surface_quadrature(surface,order=3)
        total_vector=np.zeros(3);total_area=0.;feed_area=0.
        for patch in surface['patches']:
            area=float(quad[patch['id']]['weights_m2'].sum())
            total_vector+=np.array(patch['normal'])*area;total_area+=area
            if patch['role']=='feed':feed_area+=area
            if 2 in patch['uv_axes']:
                z=patch['uv_axes'].index(2);b=patch['uv_bounds_m']
                assert not b[z]<0.<b[z+2]
                assert not b[z]<-1e-6<b[z+2]
        widths=(np.array(obs['control_bounds_um'])[3:]-obs['control_bounds_um'][:3])*1e-6
        assert total_area==pytest.approx(2*sum(widths[i]*widths[j] for i,j in ((0,1),(0,2),(1,2))))
        assert np.max(abs(total_vector))<1e-25
        assert feed_area==pytest.approx(2e-12)
        assert obs['control_bounds_um'][1]>1.  # source sheet ends at y=1 um
        assert obs['impressed_source_intersects_volume'] is False


@pytest.mark.parametrize('mutation',[
    lambda r:r['scene']['ports'][0]['integration_line_um'][0].__setitem__(1,-.5),
    lambda r:r['scene']['numerical_geometry']['conductors'][1].update(conductivity_S_m=1e8),
    lambda r:r['observations'][0]['control_surface']['patches'].pop(),
    lambda r:r['observations'][0].update(impressed_source_intersects_volume=True),
    lambda r:r.update(eligible_for_amplifier=True),
    lambda r:r['scene'].pop('calibration_scope'),
])
def test_frozen_control_rejects_changed_geometry_observations_or_admission(mutation):
    record=compile_electrode_control(created_at=STAMP);mutation(record)
    with pytest.raises(ValueError,match='differs'):validate_electrode_control(record)


def test_exact_same_primitives_and_independent_columns_reach_existing_backends():
    scene=compile_electrode_control(created_at=STAMP)['scene']
    request=build_hfss_request(scene,created_at=STAMP,frequencies_hz=[60e9],adaptive_frequency_hz=60e9,
        maximum_passes=12,local_max_length_um=.25,source_basis_id='control-rms')
    assert request['simir']['metadata']['rfic60']['canonical_scene']==scene
    assert request['native_execution_verified'] is False
    compiled=lower_scene(scene,policy=GridPolicy(maximum_interior_step_um=(1.,1.,.5),maximum_cells=220320))
    assert compiled['grid']['total_cells']<=220320
    assert compiled['source_current_density_A_m2'].shape[1]==3
    assert np.linalg.matrix_rank(compiled['source_current_density_A_m2'])==3
    assert independent_geometry_manifest(scene)['canonical_object_count']==len(scene['numerical_geometry']['conductors'])+len(scene['numerical_geometry']['background_volumes'])
    assert not compiled['qualified']


@pytest.fixture(scope='module')
def parent():
    scene=compile_unique_candidate60()
    selected={k:[] for k in ('Q1','RSTAB','TAP')}
    for index,shape in enumerate(scene['layout']['flattened_shapes']):
        name=shape['instance_id']
        if name not in selected or (name=='Q1' and shape['layer_id']!='gds:26:0') or (name=='TAP' and shape['layer_id']!='gds:1:0'):continue
        selected[name].append(dict(layout_index=index,object_id=shape['id'],layer_id=shape['layer_id']))
    return scene,prospective_descriptor(scene,selected,created_at=STAMP)


def test_parent_mapping_preserves_every_native_term_and_separates_only_bulk_cuts(parent):
    scene,descriptor=parent;before=deepcopy(scene)
    record=compile_parent_ownership(scene,descriptor)
    assert validate_parent_ownership(record,scene)==record and scene==before
    restored=deepcopy(record['mapped_compact_devices'])
    for device in restored:
        if device['id'] in ('Q1','RSTAB'):device['terminals']['BN']='BN'
        if device['id']=='TAP':device['terminals']['SUB']='BN'
    assert restored==scene['partition']['devices']
    assert [p['physical_node'] for p in record['native_terminal_cuts']]==['Q1_BN','RSTAB_BN','TAP_SUB']
    assert record['compact_local_terms']['Q1']['Rsub_ohm']==1300.
    assert record['compact_local_terms']['Q1']['Csub_F']==pytest.approx(8e-15)
    assert record['compact_local_terms']['TAP']['geometry_R_ohm']==pytest.approx(81.66666666666667)
    assert record['physical_eligibility'] is False


@pytest.mark.parametrize('mutation',[
    lambda r:r['mapped_compact_devices'][0]['terminals'].update(BN='BN'),
    lambda r:r['mapped_compact_devices'][0]['parameters'].update(Nx=8),
    lambda r:r['compact_local_terms']['Q1'].update(Rsub_ohm=0.),
    lambda r:r.update(physical_eligibility=True),
    lambda r:r['uncertainty'].update(fitted_native_parameters_allowed=True),
])
def test_parent_mapping_rejects_short_reparameterization_or_unearned_proof(parent,mutation):
    scene,descriptor=parent;record=compile_parent_ownership(scene,descriptor);mutation(record)
    with pytest.raises(ValueError,match='differs'):validate_parent_ownership(record,scene)


@pytest.mark.parametrize('kwargs',[dict(halo_um=.1),dict(depth_um=3.),dict(conductivity_S_m=float('inf')),dict(domain_scale=3.),dict(halo_um=True)])
def test_unsupported_geometry_alternatives_do_not_redefine_envelope(kwargs):
    with pytest.raises(ValueError):compile_electrode_control(created_at=STAMP,**kwargs)


@pytest.mark.parametrize('bad',[None,[],42])
def test_saved_scene_rejects_nonmapping_with_explicit_contract_error(bad):
    with pytest.raises(ValueError,match='schema'):validate_scene(bad)
    with pytest.raises(ValueError,match='schema'):validate_native_inputs(bad,purpose='qualification')
