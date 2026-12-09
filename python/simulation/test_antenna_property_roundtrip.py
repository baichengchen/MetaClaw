"""Detailed property persistence and real compiler checks; no native launch."""
from copy import deepcopy

import pytest

from metaclaw_core.antenna_scene import validate_scene
from metaclaw_core.tests.test_antenna_scene import scene_fixture
from metaclaw_core.yaml_io import read_yaml
from simulation.antenna_workspace import AntennaWorkspace
from simulation.simir.antenna_scene import build_antenna_scene
from simulation.adapters.hfss_construction import canonical_design
from simulation.adapters.hfss_construction.backend import load_backend


def edited_scene():
    value = scene_fixture()
    value['revision'] += 1
    value['materials'].append({'id': 'created-laminate', 'epsilon_r': 4.1, 'mu_r': 1.2,
                              'loss': {'kind': 'loss_tangent', 'tan_delta': .015}})
    value['dielectrics'][0]['material_id'] = 'created-laminate'
    value['materials'].pop(0)
    # Rename and reverse both declared terminals and the voltage path together.
    port = value['ports'][0]
    port['id'] = 'Feed1'
    port['positive_conductor_ids'], port['negative_conductor_ids'] = (
        port['negative_conductor_ids'], port['positive_conductor_ids'])
    port['integration_line_m'].reverse()
    return value


def test_edited_material_assignment_and_port_path_reconstruct_exact_hfss_model():
    value = edited_scene()
    original = deepcopy(value)
    result = build_antenna_scene({'scene': value, 'candidate': {'id': 'initial', 'conductor_ids': ['left']}},
                                created_at='2026-10-08T00:00:00.000Z')
    assert value == original
    assert result['request']['scene'] == original
    doc = result['simir']
    assert canonical_design.validate_design(doc, rebuild=True)['kind'] == 'antenna_scene'
    material = doc['materials'][0]
    em = material['domains']['em']
    assert em['relative_permittivity']['value'] == 4.1
    assert em['relative_permeability']['value'] == 1.2
    assert em['conductivity']['value'] == 0
    assert em['loss_tangent']['value'] == .015
    node = next(item for item in doc['nodes'] if item['id'] == result['object_mapping']['substrate'])
    assert node['material_slots'] == [{'slot': 'body', 'material_id': material['id']}]
    waveform = doc['excitations'][0]['waveform']
    assert waveform['integration_line'] == {'start': [1, -.5, 0], 'end': [-1, -.5, 0]}
    assert waveform['signal_node'] == result['object_mapping']['negative']
    assert waveform['reference_node'] == result['object_mapping']['positive']
    backend = load_backend()
    assert backend.material_definition_errors(doc) == []
    assert backend.material_reference_errors(doc) == []
    assert backend.port_excitation_errors(doc) == []


class PreparationRecorder:
    """Records lifecycle input only; deliberately supplies no numerical result."""
    solver = 'harp_v1'

    def __init__(self):
        self.scenes = []

    def capabilities(self, scene, settings):
        self.scenes.append(deepcopy(scene))
        return {'solver': self.solver, 'ready': True, 'requirements': [], 'resource': {}, 'limits': {}}

    def prepare(self, scene, settings, output_dir, emit, cancellation):
        self.scenes.append(deepcopy(scene))
        return {'meaning': 'lifecycle test only; no solver execution', 'scene': deepcopy(scene)}


def test_full_material_crud_and_explicit_drive_persist_through_workspace_reopen(tmp_path):
    value = edited_scene()
    value['materials'][0].pop('epsilon_r')
    value['materials'][0]['epsilon_r_diagonal'] = [2.8, 3.1, 3.4]
    value['excitations'] = [{'id': 'Drive1', 'kind': 'lumped_current', 'port_id': 'Feed1',
                             'amplitude_a': .04, 'phase_rad': .25}]
    recorder = PreparationRecorder()
    owner = AntennaWorkspace(tmp_path, adapters={'harp_v1': recorder})
    row = owner.dispatch(['preparations'], 'POST', {'scene': value, 'solver': 'harp_v1', 'settings': {'seconds': 30}})
    owner.threads[row['id']].join(5)
    assert not owner.threads[row['id']].is_alive()
    saved = owner.get(row['id'])
    assert saved['status'] == 'succeeded', saved.get('error')
    assert all(seen == value for seen in recorder.scenes)
    assert read_yaml(tmp_path / row['id'] / 'job.yaml')['payload']['scene'] == value
    value['materials'][0]['epsilon_r_diagonal'][0] = 900
    reopened = AntennaWorkspace(tmp_path, adapters={}).get(row['id'])
    assert reopened['scene'] == saved['scene']
    assert reopened['scene']['materials'][0]['epsilon_r_diagonal'] == [2.8, 3.1, 3.4]


@pytest.mark.parametrize('change,reason', [
    (lambda value: value['materials'].clear(), 'unknown material'),
    (lambda value: value['ports'][0]['positive_conductor_ids'].append('negative'), 'distinct fixed conductors'),
    (lambda value: value['ports'][0]['integration_line_m'][0].__setitem__(0, .0005), 'contact'),
])
def test_invalid_property_edits_are_rejected_before_dispatch(change, reason):
    value = edited_scene()
    change(value)
    with pytest.raises(ValueError, match=reason):
        validate_scene(value)
