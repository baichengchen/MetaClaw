"""Canonical RFIC array element/setup contracts; native preparation is inert here."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from metaclaw_core.rfdesign import create_project, generate_physical
from metaclaw_solvers.rfic_array_em import project_pipeline as pipeline
from simulation import canonical_project_pipeline as shared
from simulation.adapters.hfss_construction.quantities import source_values_equal


def request(delta=0):
    return {'tool': pipeline.TOOL, 'parameters': {'patch_length_delta_percent': delta}}


@pytest.fixture(scope='module')
def packages():
    return [pipeline.preview_tool(request(delta)) for delta in (0, .5, -.5)]


def test_default_uses_actual_ui_reference_and_existing_canonical_project(packages):
    repo = Path(__file__).resolve().parents[4]
    ui = json.loads((repo/'demos/metaRayBan_antenna/site/lib/rfic-array4x4-reference.json').read_text(encoding='utf-8'))
    p = packages[0]
    assert p['canonical'] == ui['project'] == create_project()
    assert p['generation']['canonical_schema'] == 'metahz.rfdesign-project/v1'
    assert p['generation']['geometry_nodes'] == 6
    assert p['native_launches'] == p['analyze_calls'] == 0
    assert p['facts']['source']['revision_id'] == 'rev_0001'
    assert p['facts']['source']['included_shape_ids'] == p['source']['included_shape_ids']


def test_facts_match_independent_canonical_physical_shapes(packages):
    for p in packages:
        canonical_shapes = {s['id']: s for s in generate_physical(p['canonical'])['shapes']}
        facts = p['facts']; geometry = facts['geometry']
        assert geometry['kind'] == 'rfic_array_patch' and geometry['units'] == 'mm'
        assert {row['role'] for row in geometry['solids']} == {'substrate', 'ground', 'ild', 'patch', 'feed'}
        assert len(geometry['solids']) == 5 and len(p['simir']['nodes']) == 6
        for row in geometry['solids']:
            shape = canonical_shapes[row['source_shape_id']]
            assert row['bounds_mm'] == pytest.approx([x * 1000 for x in shape['bbox_m']], abs=1e-12)
            assert row['material'] == shape['material_ref']
            assert row['volume_mm3'] > 0
        port = geometry['port']; shape = canonical_shapes[port['source_shape_id']]
        vertices = port['vertices_mm']
        bounds = [min(v[k] for v in vertices) for k in range(3)] + [max(v[k] for v in vertices) for k in range(3)]
        assert bounds == pytest.approx([x * 1000 for x in shape['bbox_m']], abs=1e-12)
        assert port['reference_impedance_ohm'] == 50
        assert port['renormalize'] is False and port['deembed'] is False
        assert port['integration_line_mm'][0][2] > port['integration_line_mm'][1][2]
        assert 'power_w' not in port and 'phase_deg' not in port


def test_nondefault_transaction_changes_only_owned_patch_and_antenna_feed(packages):
    base = packages[0]
    before = {s['id']: s['bbox_m'] for s in generate_physical(base['canonical'])['shapes']}
    for p in packages[1:]:
        after = {s['id']: s['bbox_m'] for s in generate_physical(p['canonical'])['shapes']}
        assert {key for key in before if before[key] != after[key]} == {
            'shape.ant_ch_00.patch', 'shape.feed_ch_00.trace_antenna_side'}
        assert p['canonical']['revision']['design_revision_id'] == 'rev_0002'
        assert p['canonical']['revision']['parent_revision_id'] == 'rev_0001'
        assert p['facts']['geometry']['port'] == base['facts']['geometry']['port']
        assert p['facts']['source']['reference_planes_unchanged'] is True


def test_three_physical_materials_and_separate_source_bound_air_profile(packages):
    p = packages[0]
    assert len(p['source']['simir']['materials']) == len(p['facts']['materials']) == 3
    assert p['simir']['materials'][:-1] == p['source']['simir']['materials']
    air = p['simir']['materials'][-1]
    assert air['id'] == 'array_patch_air' and air['backend_names'] == {'hfss': 'air'}
    assert {k: v['value'] for k, v in air['domains']['em'].items()} == {
        'relative_permittivity': 1, 'relative_permeability': 1, 'conductivity': 0, 'loss_tangent': 0}
    assert p['facts']['environment'] == p['adapter_options']['environment']
    assert not any(slot.get('material_id') == air['id'] for n in p['simir']['nodes'] for slot in n['material_slots'])
    assert p['simir']['metadata']['array_patch']['source_project'] == p['canonical']
    assert p['simir']['metadata']['array_patch']['adapter_options'] == p['adapter_options']
    g = p['facts']['geometry']; padding = g['radiation_region']['padding_mm']
    assert padding == pytest.approx(299792458 / 60e9 * .5 * 1000)
    assert g['radiation_region']['required_bounds_mm'] == pytest.approx(
        [x - padding for x in g['bounds_mm'][:3]] + [x + padding for x in g['bounds_mm'][3:]])


def test_unsolved_reduced_scope_and_future_results_never_admit_a_solve(packages):
    p = packages[0]; s = p['simir']; source = p['source']
    assert s['metadata']['project_file_only'] == pipeline.MARKER
    assert 'canonical_design' not in s['metadata']
    assert source['channel_indices'] == [0] and source['reduced_pilot'] is True
    assert len(source['included_shape_ids']) == 6 and source['omitted_shape_ids']
    assert len(s['excitations']) == len(s['boundaries']) == len(s['studies']) == 1
    study = s['studies'][0]
    assert study['frequency'] == {'value': 60, 'unit': 'GHz'}
    assert study['solver_hints']['evidence_policy']['max_delta_s'] == .01
    assert 'sweeps' not in study
    assert study['outputs'] == [{'kind': 'custom', 'format': 'native', 'target': 'native_project',
        'properties': {'schema': 'metaclaw.native-project-artifact/1', 'project_file_only': True}}]
    assert source['simir']['studies'][0]['outputs'][0]['kind'] == 's_parameters'
    losses = p['assessment']['losses']
    assert any(loss['code'] == 'hfss_mesh_policy_recommendations' for loss in losses)
    assert any('unconverged' in text.lower() for text in p['limitations'])


def test_actual_producer_marker_refuses_both_generic_and_canonical_solve_admission(packages):
    from simulation.adapters.hfss_construction import canonical_design
    from simulation.adapters.hfss_construction.backend import load_backend
    backend = load_backend()
    for marker in (pipeline.MARKER, False):
        simir = deepcopy(packages[0]['simir'])
        simir['metadata']['project_file_only'] = marker
        plan = backend.generic_native_solve_acceptance_plan(simir)
        assert plan['accepted'] is False and plan['candidate_profiles'] == {}
        assert plan['reasons'] == [{'code': 'project_file_only_has_no_simulation_authority'}]
        with pytest.raises(ValueError, match='no canonical simulation authority'):
            canonical_design.validate_design(simir, rebuild=True)


def test_modular_owner_materializes_even_unused_environment_air(packages):
    from simulation.adapters.hfss_construction import materials
    from simulation.test_hfss_construction_materials_setups import FakeHfss, FakeMaterial, backend as make_backend
    simir = deepcopy(packages[0]['simir'])
    simir['materials'] = simir['materials'][-1:]
    simir['nodes'], simir['parameters'] = [], []
    backend = make_backend.__wrapped__()
    hfss = FakeHfss()
    hfss.materials.entries['air'] = FakeMaterial(name='air')
    report = materials.apply(hfss, simir, backend, {})
    assert report['material_plan']['unused_material_ids'] == ['array_patch_air']
    assert report['native_definition_count'] == 1
    record = report['material_definitions']['array_patch_air']
    assert record['native_name'] == 'air'
    assert record['properties'] == {'permittivity': 1., 'permeability': 1.,
                                    'conductivity': 0., 'dielectric_loss_tangent': 0.}
    assert record['native_constitutive_readback']['verified'] is True
    assert record['native_constitutive_readback']['cached_material_properties_used_as_evidence'] is False


@pytest.mark.parametrize('bad', [{}, {'patch_length_delta_percent': 0, 'path': 'file'},
    {'patch_length_delta_percent': True}, {'patch_length_delta_percent': '0.5%'},
    {'patch_length_delta_percent': 1.01}, {'patch_length_delta_percent': -1.01},
    {'patch_length_delta_percent': float('inf')}, {'patch_length_delta_percent': float('nan')},
    {'patch_length_delta_percent': 1e-12}])
def test_closed_parameter_bounds_and_subgrid_proposals_refuse(bad):
    with pytest.raises(ValueError):
        pipeline.preview_tool({'tool': pipeline.TOOL, 'parameters': bad})


@pytest.mark.parametrize('mutate', [
    lambda p: p['canonical']['technology']['materials']['dev_oxide'].update(relative_permittivity=5),
    lambda p: p['source']['port_bindings'][0]['physical_port']['reference_plane']['origin_m'].__setitem__(0, 0),
    lambda p: p['simir']['materials'][-1]['domains']['em']['conductivity'].update(value=.01),
    lambda p: p['simir']['metadata']['project_file_only'].update(solve_authorized=True),
    lambda p: p['simir']['studies'][0]['frequency'].update(value=61),
    lambda p: p['facts']['geometry']['solids'][0]['bounds_mm'].__setitem__(0, 0),
    lambda p: p['facts']['geometry']['port']['vertices_mm'][0].__setitem__(0, 0),
    lambda p: p['facts']['parameters'].update(patch_length_delta_percent=.5),
    lambda p: p['adapter_options']['environment'].update(mu_r=2),
])
def test_whole_source_ports_materials_options_and_preview_are_recompiled(packages, mutate):
    p = deepcopy(packages[0]); mutate(p)
    with pytest.raises(ValueError, match='changed'):
        pipeline.recompile(p)


def test_raw_json_finite_quantity_boundary_preserves_zero_and_equivalent_values(monkeypatch):
    def parsed(text):
        monkeypatch.setattr(sys, 'stdin', io.StringIO(text))
        return shared.read_json()
    assert parsed('{"value":5e-1}') == {'value': .5}
    assert parsed('{"value":0e-999}') == {'value': 0}
    for token in ('1e-999', 'NaN', 'Infinity', '1e999'):
        with pytest.raises(ValueError):
            parsed('{"value":'+token+'}')
    with pytest.raises(ValueError):
        pipeline.preview_tool({'tool': pipeline.TOOL, 'parameters': {'patch_length_delta_percent': '1furlong'}})


def test_shared_export_inert_once_and_canonical_design_id_receipt(packages, tmp_path):
    calls = []
    def stage(simir, root, **kwargs):
        calls.append('stage'); root.mkdir()
        bound = json.loads(simir.read_text(encoding='utf-8'))
        assert bound['metadata']['project_file_only']['solve_authorized'] is False
        assert len(bound['materials']) == 4
    def run(root, **kwargs):
        calls.append('run'); assert kwargs == {'timeout_seconds': 600}
        project = root/'model.aedt'
        project.write_bytes(b"$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n")
        return {'accepted': True, 'status': 'prepared_saved_reopened', 'analyze_calls': 0,
                'native_reopened': True, 'owned_desktop_released': True, 'project_path': str(project)}
    result = pipeline.export_package(packages[0], tmp_path/'RFIC_Array_Patch_Element.aedt', tmp_path/'native',
        allow_native_prepare=True, stage_function=stage, run_function=run)
    assert calls == ['stage', 'run']
    assert result['canonical_model_id'] == 'design_monolithic_on_die'
    assert result['analyze_calls'] == result['mesh_generation_calls'] == 0
    assert result['scientifically_qualified'] is False
    assert result['generation']['tool'] == pipeline.TOOL


def test_export_requires_opt_in_and_original_budget_without_stage(packages, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail('No preparation dispatch is permitted')
    for options in ({}, {'allow_native_prepare': True, 'timeout_seconds': 601},
                    {'allow_native_prepare': True, 'timeout_ceiling_seconds': 1800},
                    {'allow_native_prepare': True, 'recompiler': lambda x: x}):
        with pytest.raises(ValueError):
            pipeline.export_package(packages[0], tmp_path/'output.aedt', tmp_path/'native',
                                    stage_function=forbidden, run_function=forbidden, **options)


def test_actual_module_cli_preview_is_source_only_and_reproducible(packages):
    environment = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[3])}
    run = subprocess.run([sys.executable, '-m', 'metaclaw_solvers.rfic_array_em.project_pipeline', 'preview'],
                         input=json.dumps(request(.5)), text=True, capture_output=True, timeout=30, env=environment)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert source_values_equal(result, packages[1])
    assert result['native_launches'] == result['analyze_calls'] == 0
