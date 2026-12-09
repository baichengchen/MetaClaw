"""Physical revised-access checks; passing source geometry is not native proof."""
from copy import deepcopy
import pytest

from metaclaw_solvers.rfic_inverse.contract60 import validate_native_inputs,validate_layout_identities
from metaclaw_solvers.rfic_inverse.design60 import (
    compile_unique_candidate60,compile_local_access_candidate60,export_gds60,validate_local_port_clearance,
)
from metaclaw_solvers.rfic_inverse.physical_checks60 import _gds_identity
from metaclaw_solvers.rfic_inverse.interface60 import compile_composition_manifest,validate_composition_manifest


@pytest.fixture(scope='module')
def pair():return compile_unique_candidate60(),compile_local_access_candidate60()


def test_only_declared_connected_return_geometry_is_added_no_compact_shape_changed(pair):
    original,revised=pair
    old=original['layout']['flattened_shapes'];new=revised['layout']['flattened_shapes']
    assert len(new)==2843 and new[:len(old)]==old
    assert all(s['ownership']=='em' and s['net_id']=='RETURN' for s in new[len(old):])
    assert revised['layout']['physical_pins']==original['layout']['physical_pins']
    assert revised['netlist']==original['netlist']
    assert revised['construction_check']['status']=='passed'
    assert revised['construction_check']['conductor_count']==238
    assert validate_layout_identities(revised)['unique_layout_objects']==2843
    assert revised['qualification']['status']=='unqualified'
    assert revised['parent_candidate_id']==original['candidate_id']


def test_finite_local_basis_retains_all_model_terminals_without_remote_return_short(pair):
    _,scene=pair
    assert len(scene['ports'])==16
    ready=[p for p in scene['ports'] if p['aperture_um'] is not None]
    assert len(ready)==13
    assert scene['local_port_clearance']['checked_metal_sheets']==13
    assert all(p['negative_node']!='RETURN_PAD' for p in scene['ports'])
    nodes={p[k] for p in scene['ports'] for k in ('positive_node','negative_node')}
    assert {'Q1_BN','RSTAB_BN','TAP_SUB'}<=nodes and 'BN' not in nodes
    assert all(set(d['terminals'].values())<=nodes for d in scene['partition']['devices'])
    with pytest.raises(ValueError,match='unresolved|unqualified'):validate_native_inputs(scene,purpose='qualification')


def test_actual_export_and_independent_layer_polygon_label_import_match(pair,tmp_path):
    _,scene=pair;out=tmp_path/'layout.gds'
    export_gds60(scene,out);_gds_identity(scene,out)
    altered=deepcopy(scene)
    next(p for p in altered['ports'] if p['id']=='RF_IN')['gds_label']['origin_um'][0]+=.1
    with pytest.raises(ValueError,match='label'):_gds_identity(altered,out)


def test_local_sheet_rejects_unrelated_crossing_conductor(pair):
    _,original=pair;scene=deepcopy(original)
    scene['numerical_geometry']['conductors'].append(dict(object_id='shorting_test_prism',layer_id='test',
        outer_um=[[6.,79.],[8.,79.],[8.,81.],[6.,81.]],holes_um=[],z_min_um=11.,thickness_um=4.,
        conductivity_S_m=5e7,relative_permittivity=1.,net_id='foreign'))
    with pytest.raises(ValueError,match='RF_IN.*crosses conductor'):validate_local_port_clearance(scene)


@pytest.mark.parametrize('transfer',[.25,.5])
def test_reference_transfer_cannot_hide_a_source_sheet_through_the_resistor_metal(transfer):
    with pytest.raises(ValueError,match='RSTAB_P__RSTAB_N.*crosses conductor'):
        compile_local_access_candidate60(transfer_length_um=transfer)


def test_new_geometry_cannot_reuse_historical_candidate_identity():
    with pytest.raises(ValueError,match='new candidate'):
        compile_local_access_candidate60(candidate_id='seed60_unique')


def test_composition_manifest_is_exactly_bound_and_does_not_change_checked_scene(pair):
    _,scene=pair;before=deepcopy(scene)
    manifest=compile_composition_manifest(scene)
    assert validate_composition_manifest(manifest,scene)==manifest and scene==before
    assert {d['device_id']:d['reference_terminal'] for d in manifest['devices']}=={
        'Q1':'E','CIN':'TIE','CBYP':'TIE','COUT':'TIE','RSTAB':'MINUS0','TAP':'TIE'}
    assert sum(len(d['voltage_coordinates']) for d in manifest['devices'])==12
    assert manifest['physical_eligibility'] is False
    bad=deepcopy(manifest);bad['devices'][0]['reference_node']='RETURN_PAD'
    with pytest.raises(ValueError,match='differs'):validate_composition_manifest(bad,scene)
    foreign=deepcopy(scene);foreign['candidate_id']='foreign'
    with pytest.raises(ValueError,match='differs'):validate_composition_manifest(manifest,foreign)


def test_explicit_proposal_lineage_survives_access_revision_without_new_inference():
    proposal = dict(source='retained_test_proposal', proposal={'operations': [
        dict(parameter_id='input_line_width_um', value_um=2.5)]}, feedback_evaluation_ids=[])
    retained = deepcopy(proposal)
    result = compile_local_access_candidate60({'input_line_width_um': 2.5},
        candidate_id='proposal_local', source_candidate_id='proposal_unique',
        original_candidate_id='proposal_original', lineage=proposal)
    baseline = compile_local_access_candidate60({'input_line_width_um': 2.5},
        candidate_id='proposal_local', source_candidate_id='proposal_unique',
        original_candidate_id='proposal_original')
    assert result['lineage']['source_lineage']['source_lineage'] == retained
    assert result['lineage']['original_candidate_id'] == 'proposal_original'
    assert result['parent_candidate_id'] == 'proposal_unique'
    assert result['lineage']['model_reinvoked'] is False
    assert result['lineage']['physical_feedback_claimed'] is False
    assert result['lineage']['evidence_inherited'] is False
    assert result['qualification']['status'] == 'unqualified'
    for key in ['layout', 'numerical_geometry', 'ports', 'partition', 'parameters']:
        assert result[key] == baseline[key]
    assert proposal == retained
    result['lineage']['source_lineage']['source_lineage']['proposal']['operations'][0]['value_um'] = 4.
    assert proposal == retained
