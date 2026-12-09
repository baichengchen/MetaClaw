"""Exact source-only conditional HFSS lowering; never native solve evidence."""
from copy import deepcopy
from decimal import Decimal

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import hfss60_conditional as subject
from metaclaw_solvers.rfic_inverse.conditional_interface60 import _overlap, _volume
from metaclaw_solvers.rfic_inverse.tests.test_conditional_interface60 import source, compiled


@pytest.fixture(scope='module')
def lowered(source, compiled):
    return subject.build_conditional_hfss_request(source, compiled,
        created_at='2026-09-29T00:00:00.000+00:00', frequencies_hz=[60e9],
        adaptive_frequency_hz=60e9, maximum_passes=12,
        local_max_length_um=.8, source_basis_id='s1_full_16plus1_v1')


def test_exact_original_source_and_declared_conditional_materials_retained(lowered, source, compiled):
    assert lowered['binding']['conditional_interface'] == compiled
    assert lowered['binding']['conditional_interface']['source_scene'] == source
    assert lowered['simir']['metadata']['rfic60']['canonical_scene']['parameters'] == source['parameters']
    assert lowered['simir']['metadata']['rfic60']['canonical_scene']['domain'] == source['domain']
    manifest = lowered['material_manifest']
    assert manifest['original_conductor_primitive_count'] == 241
    assert manifest['all_finite_material_volumes_disjoint']
    assert not manifest['artificial_compact_vacuum_added']
    assert manifest['epi_electrode_replacement_um3'] == compiled['material_volume_um3']
    boxes = [body['bounds_um'] for body in manifest['objects']]
    assert not any(_overlap(a, b) for i, a in enumerate(boxes) for b in boxes[:i])
    for row in manifest['background_volume_accounting']:
        assert Decimal(row['remaining_volume_um3'])+Decimal(row['conductor_replacement_um3']) == Decimal(row['original_volume_um3'])
    original_ids = {item for row in manifest['objects'] if row['role'] == 'conductor'
                    for item in row['original_primitive_ids']}
    assert original_ids == {row['object_id'] for row in compiled['external_conductors']+compiled['numerical_electrodes']}
    assert all(body['material']['conductivity_S_m'] > 0 for body in lowered['geometry_manifest']['objects'] if body['role'] == 'conductor')


def test_all26_floating_pec_caps_and16_signed_sources_are_exact(lowered, compiled):
    assert len(lowered['cap_manifest']) == 26
    assert len(lowered['port_manifest']) == 16
    boundaries = lowered['simir']['boundaries']
    assert sum(b['kind'] == 'pec' for b in boundaries) == 26
    assert sum(b['kind'] == 'radiation' for b in boundaries) == 6
    for row, (identity, original) in zip(lowered['cap_manifest'], compiled['unique_caps'].items()):
        assert row['contact_id'] == identity and row['corners_um'] == original['corners_um']
        assert not row['grounded'] and not row['voltage_fixed'] and not row['added_material']
        assert row['source_ids'] == original['source_ids']
    for source, port, original in zip(lowered['simir']['excitations'], lowered['port_manifest'], compiled['ports']):
        assert port['canonical_port_id'] == original['id']
        assert port['integration_line_um'] == original['integration_line_um']
        assert port['reference_plane'] == original['reference_plane']
        assert source['waveform']['integration_line']['start'] == original['integration_line_um'][0]
        assert source['waveform']['integration_line']['end'] == original['integration_line_um'][1]
    assert lowered['simir']['metadata']['rfic60_conditional']['original_source_incidence'] == compiled['source_incidence']


def test_final_simir_schema_and_existing_adapter_assess_without_launch(lowered):
    from simulation.simir.validate import validate_simir
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    assert validate_simir(lowered['simir']) == []
    assessment = HfssPyaedtAdapter().assess(lowered['simir'])
    assert assessment.compatible
    assert not lowered['final_adapter_assessment_performed']
    assert lowered['purpose'] == 'conditional_diagnostic'
    assert not lowered['contained_runner_compatible']
    assert not lowered['native_input_qualified'] and not lowered['native_execution_admitted']
    assert not lowered['physical_qualification'] and not lowered['production_admission']


def test_finite_volume_mesh_policy_does_not_silently_change_conductor_model(lowered):
    policy = lowered['simir']['metadata']['rfic60']['finite_volume_material_policy']
    assert policy['solve_inside'] is True
    conditional = lowered['simir']['metadata']['rfic60_conditional']
    assert conditional['finite_volume_conductors']
    assert not conditional['surface_impedance_substitution']
    bodies = lowered['geometry_manifest']['objects']
    assert len(policy['objects']) == len(bodies)+1
    assert lowered['simir']['studies'][0]['solver_hints']['evidence_policy']['max_delta_s'] == .01


def test_identical_material_definitions_share_without_changing_any_body_physics(lowered):
    from simulation.simir.models import material_from_em_properties
    simir=lowered['simir'];sharing=simir['metadata']['rfic60_conditional']['material_definition_sharing']
    assert sharing['original_definition_count']==2215 and sharing['shared_definition_count']<30
    assert not sharing['geometry_or_material_coefficients_changed']
    materials={row['id']:row for row in simir['materials']}
    nodes={row['id']:row for row in simir['nodes']}
    for body in lowered['geometry_manifest']['objects']:
        p=body['material'];prior=material_from_em_properties('material_'+body['native_id'],
            dict(eps_r=p['relative_permittivity'],mu_r=p['relative_permeability'],sigma_S_m=p['conductivity_S_m'],
                loss_tangent=p['loss_tangent']),source_ref='physical_source')
        assigned=materials[nodes[body['native_id']]['material_slots'][0]['material_id']]
        assert {k:v for k,v in assigned.items() if k not in ('id','name','aliases')} == {k:v for k,v in prior.items() if k not in ('id','name','aliases')}
        assert sharing['original_material_id_to_shared_id'][prior['id']]==assigned['id']


def test_material_sharing_preserves_unequal_coefficients_and_provenance():
    from simulation.simir.models import material_from_em_properties
    def material(name,sigma,source='physical_source'):
        return material_from_em_properties(name,dict(eps_r=1.,mu_r=1.,sigma_S_m=sigma,loss_tangent=0.),source_ref=source)
    rows=[material('a',10.),material('b',10.),material('c',11.),material('d',10.,'different_source')]
    simir=dict(materials=deepcopy(rows),nodes=[dict(id=str(i),material_slots=[dict(slot='body',material_id=row['id'])]) for i,row in enumerate(rows)])
    report=subject._share_identical_material_definitions(simir)
    assert report['shared_definition_count']==3
    assert [row['material_slots'][0]['material_id'] for row in simir['nodes']]==[rows[i]['id'] for i in (0,0,2,3)]


def test_exact_reconstruction_and_native_refusal(lowered):
    assert subject.validate_conditional_hfss_request(lowered) == lowered
    with pytest.raises(ValueError, match='explicit bounded conditional native controls'):
        subject.validate_conditional_hfss_request(lowered, require_native=True)


@pytest.mark.parametrize('defect', ['missing_cap', 'changed_material', 'qualification'])
def test_modified_static_request_cannot_pass_reconstruction(lowered, defect):
    changed = deepcopy(lowered)
    if defect == 'missing_cap':
        changed['simir']['boundaries'].pop()
    elif defect == 'changed_material':
        changed['simir']['materials'][0]['domains']['em']['conductivity']['value'] *= 2
    else:
        changed['physical_qualification'] = True
    with pytest.raises(ValueError, match='source reconstruction'):
        subject.validate_conditional_hfss_request(changed)


def test_changed_conditional_electrode_is_not_repaired(source, compiled):
    changed = deepcopy(compiled)
    changed['numerical_electrodes'][0]['thickness_um'] *= 2
    with pytest.raises(ValueError, match='exact original-scene'):
        subject.build_conditional_hfss_request(source, changed,
            created_at='2026-09-29T00:00:00.000+00:00', frequencies_hz=[60e9],
            adaptive_frequency_hz=60e9, maximum_passes=12,
            local_max_length_um=.8, source_basis_id='s1_full_16plus1_v1')


@pytest.fixture(scope='module')
def region_lowered(source,compiled,lowered):
    return subject.build_conditional_hfss_request(source,compiled,**lowered['lowering_options'],
        mesh_policy=subject.hfss60_mesh_policy.POLICY_ID)


def test_closed_region_policy_changes_only_declared_numerical_operations(region_lowered,lowered):
    assert 'mesh_policy' not in lowered['lowering_options']
    assert region_lowered['lowering_options']['mesh_policy']==subject.hfss60_mesh_policy.POLICY_ID
    restored=deepcopy(region_lowered['simir'])
    receipt=restored['metadata']['rfic60_conditional'].pop('numerical_mesh_policy')
    restored['studies'][0]['mesh']['local_refinements']=lowered['simir']['studies'][0]['mesh']['local_refinements']
    assert restored==lowered['simir']
    assert receipt['volume_operations']==2215 and receipt['source_surface_operations']==16 and receipt['cap_surface_operations']==26
    assert not receipt['geometry_changed'] and not receipt['materials_changed'] and not receipt['physical_qualification']
    from simulation.simir.validate import validate_simir
    from simulation.adapters.hfss_adapter import HfssPyaedtAdapter
    assert validate_simir(region_lowered['simir'])==[] and HfssPyaedtAdapter().assess(region_lowered['simir']).compatible


@pytest.mark.parametrize('policy',['unreviewed',True,{}])
def test_unreviewed_numerical_policy_refused_before_geometry(source,compiled,lowered,policy):
    with pytest.raises(ValueError,match='supported conditional numerical mesh'):
        subject.build_conditional_hfss_request(source,compiled,**lowered['lowering_options'],mesh_policy=policy)
