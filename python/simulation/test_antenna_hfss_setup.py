"""HFSS property edits reach stored requests and native construction; no solve."""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io
from metaclaw_core.antenna_scene import default_hfss_setup, validate_hfss_setup
from metaclaw_core.tests.test_antenna_scene import scene_fixture
from simulation.antenna_hfss import HfssAntennaAdapter
from simulation.antenna_workspace import AntennaWorkspace, CATALOG, _settings
from simulation.adapters.hfss_construction import canonical_design
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.simir.antenna_scene import build_antenna_scene
from simulation.simir.validate import validate_simir
from simulation.test_antenna_workspace import Adapter, body, finish


def setup_fixture():
    return dict(adaptive_frequency_hz=2.42e9, max_delta_s=.01, minimum_passes=3,
                minimum_converged_passes=2, maximum_passes=8, percent_refinement=20,
                basis_order=2)


def compile_setup(setup=None):
    scene = scene_fixture()
    request = {'scene': scene, 'candidate': {'id': 'current', 'conductor_ids': scene['initial_conductor_ids']}}
    if setup is not None:
        request['hfss_setup'] = setup
    return build_antenna_scene(request, created_at='2026-10-08T09:00:00.000Z')


@pytest.mark.parametrize('field,value', [
    ('adaptive_frequency_hz', 2.3e9), ('adaptive_frequency_hz', 2.6e9),
    ('adaptive_frequency_hz', True), ('adaptive_frequency_hz', float('nan')),
    ('max_delta_s', 0), ('max_delta_s', 1.1), ('max_delta_s', float('inf')),
    ('minimum_passes', 2.5), ('minimum_passes', False), ('minimum_passes', 101),
    ('minimum_converged_passes', 4), ('minimum_converged_passes', 0),
    ('maximum_passes', 2), ('maximum_passes', 101),
    ('percent_refinement', 0), ('percent_refinement', 100.1),
    ('basis_order', 0), ('basis_order', 3), ('basis_order', 1.0), ('basis_order', True),
])
def test_invalid_native_properties_fail_before_work(field, value):
    setup = setup_fixture()
    setup[field] = value
    with pytest.raises(ValueError, match='hfss_setup'):
        compile_setup(setup)
    with pytest.raises(ValueError, match='hfss_setup'):
        _settings({'hfss_setup': setup}, 'ansys_pyaedt', scene=scene_fixture())


@pytest.mark.parametrize('value', [None, {}, {'max_delta_s': .01}, 'Setup1',
                                  {**setup_fixture(), 'solution_type': 'terminal'}])
def test_partial_or_unknown_native_setup_is_not_silently_defaulted(value):
    with pytest.raises(ValueError, match='hfss_setup'):
        validate_hfss_setup(value)


def test_native_setup_lowering_and_source_rebuild_preserve_every_property():
    setup = setup_fixture()
    result = compile_setup(setup)
    doc = result['simir']
    assert validate_simir(doc) == []
    assert canonical_design.validate_design(doc, rebuild=True)['request']['hfss_setup'] == setup
    study = doc['studies'][0]
    assert study['solver_hints']['hfss_solution_type'] == 'modal'
    assert study['frequency'] == {'value': 2.42, 'unit': 'GHz'}
    assert doc['excitations'][0]['frequency'] == study['frequency']
    assert [x['value'] for x in study['sweeps'][0]['frequencies']] == scene_fixture()['frequencies_hz']
    assert study['sweeps'][0]['sweep_type'] == 'Discrete'
    native = load_backend().setup_evidence_policy_spec(study)
    assert native['valid'], native
    assert native['props'] == {'MaxDeltaS': .01, 'MinimumPasses': 3,
        'MinimumConvergedPasses': 2, 'MaximumPasses': 8, 'PercentRefinement': 20., 'BasisOrder': 2}
    changed = deepcopy(doc)
    changed['studies'][0]['solver_hints']['evidence_policy']['maximum_passes'] = 9
    with pytest.raises(ValueError, match='exact parameterized'):
        canonical_design.validate_design(changed, rebuild=True)


def test_omitting_setup_preserves_existing_defaults_and_exact_native_properties():
    original = compile_setup()
    setup = default_hfss_setup(scene_fixture()['frequencies_hz'])
    assert setup == dict(adaptive_frequency_hz=2.45e9, max_delta_s=.02, minimum_passes=2,
                        minimum_converged_passes=2, maximum_passes=12, percent_refinement=30, basis_order=1)
    explicit = compile_setup(setup)
    assert original['simir']['studies'] == explicit['simir']['studies']
    assert original['simir']['excitations'] == explicit['simir']['excitations']
    assert 'hfss_setup' not in original['request']
    assert next(item for item in CATALOG if item['id'] == 'ansys_pyaedt')['description'].startswith('Managed HFSS Driven Modal')


@pytest.mark.parametrize('solver', ['pngf', 'harp_v1', 'witwin_maxwell'])
@pytest.mark.parametrize('operation', ['readiness', 'prepare', 'evaluate', 'search'])
def test_other_engines_reject_hfss_setup_at_every_workspace_entry(tmp_path, solver, operation):
    request = body(solver)
    request['settings']['hfss_setup'] = setup_fixture()
    owner = AntennaWorkspace(tmp_path, adapters={solver: Adapter(solver)})
    with pytest.raises(ValueError, match='Unknown execution settings'):
        if operation == 'readiness':
            owner.readiness({k: request[k] for k in ('scene', 'solver', 'settings')})
        elif operation == 'prepare':
            owner.start({k: request[k] for k in ('scene', 'solver', 'settings')}, prepare=True)
        elif operation == 'evaluate':
            evaluation = {k: request[k] for k in ('scene', 'solver', 'settings')}
            evaluation['candidate'] = {'id': 'current', 'conductor_ids': ['left']}
            owner.start(evaluation, evaluate=True)
        else:
            owner.start(request)
    assert list(tmp_path.iterdir()) == []


def test_workspace_stores_reopens_and_dispatches_the_actual_setup(tmp_path):
    class CapturingAdapter(Adapter):
        def __init__(self):
            super().__init__('ansys_pyaedt')
            self.settings = []

        def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
            self.settings.append(deepcopy(settings))
            return super().evaluate(scene, candidate, settings, output_dir, emit, cancellation)

    adapter = CapturingAdapter()
    request = body('ansys_pyaedt')
    request['settings'] = {'hfss_setup': setup_fixture()}
    owner = AntennaWorkspace(tmp_path, adapters={'ansys_pyaedt': adapter})
    row = finish(owner, owner.start(request))
    assert row['status'] == 'succeeded'
    assert [item['hfss_setup'] for item in adapter.settings] == [setup_fixture(), setup_fixture()]
    request['settings']['hfss_setup']['maximum_passes'] = 99
    assert owner.get(row['id'])['settings']['hfss_setup'] == setup_fixture()
    assert AntennaWorkspace(tmp_path).get(row['id'])['settings']['hfss_setup'] == setup_fixture()


@pytest.mark.parametrize('mutation', ['wrong-engine', 'out-of-band', 'unknown-property'])
def test_reopening_rejects_invalid_stored_native_setup(tmp_path, mutation):
    request = body('ansys_pyaedt')
    request['settings'] = {'hfss_setup': setup_fixture()}
    owner = AntennaWorkspace(tmp_path, adapters={'ansys_pyaedt': Adapter('ansys_pyaedt')})
    row = finish(owner, owner.start(request))
    path = tmp_path / row['id'] / 'job.yaml'
    document = yaml_io.read_yaml(path)
    payload = document['payload']
    if mutation == 'wrong-engine':
        payload['solver'] = 'pngf'
    elif mutation == 'out-of-band':
        payload['settings']['hfss_setup']['adaptive_frequency_hz'] = 60e9
    else:
        payload['settings']['hfss_setup']['unknown'] = True
    yaml_io.write_yaml(path, document, overwrite=True)
    restored = AntennaWorkspace(tmp_path)
    assert restored.dispatch(['jobs'], 'GET') == {'jobs': []}


def test_adapter_handoff_uses_explicit_native_setup_without_solver_launch(tmp_path, monkeypatch):
    from metaclaw_hfss.runtime import design_host
    captured = []

    def native_handoff(document, *args, **kwargs):
        captured.append(deepcopy(document))
        raise RuntimeError('test-only native handoff stop')

    monkeypatch.setattr(design_host, 'run_registered_or_pinned', native_handoff)
    scene = scene_fixture()
    candidate = {'id': 'current', 'conductor_ids': scene['initial_conductor_ids']}
    with pytest.raises(RuntimeError, match='test-only native handoff stop'):
        HfssAntennaAdapter().evaluate(scene, candidate, {'hfss_setup': setup_fixture()}, tmp_path, lambda _: None, None)
    assert len(captured) == 1
    assert captured[0]['metadata']['canonical_design']['request']['hfss_setup'] == setup_fixture()
    assert yaml_io.read_yaml(tmp_path/'hfss-input.yaml') == captured[0]


def test_direct_adapter_rejects_invalid_setup_before_native_handoff(tmp_path, monkeypatch):
    from metaclaw_hfss.runtime import design_host
    monkeypatch.setattr(design_host, 'run_registered_or_pinned', lambda *a, **k: pytest.fail('Native handoff reached'))
    scene = scene_fixture()
    candidate = {'id': 'current', 'conductor_ids': scene['initial_conductor_ids']}
    for call in ('capabilities', 'prepare', 'evaluate'):
        adapter = HfssAntennaAdapter()
        args = (scene, {'hfss_setup': {}})
        if call == 'evaluate':
            args = (scene, candidate, {'hfss_setup': {}}, tmp_path, lambda _: None, None)
        elif call == 'prepare':
            args += (tmp_path, lambda _: None, None)
        with pytest.raises(ValueError, match='hfss_setup'):
            getattr(adapter, call)(*args)
    assert list(tmp_path.iterdir()) == []
