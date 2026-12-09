"""Production joint13 placement boundaries.

Synthetic project/geometry tests, never evidence that the actual PA fits.
Imports the actual production module; synthetic fixtures confer no native qualification.
"""
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign.process_geometry import source_input

from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject


@pytest.fixture
def project():
    return rfdesign.create_project(project_id='joint13_boundary_fixture')


def request(project):
    return dict(expected_revision_id=project['revision']['design_revision_id'],
                idempotency_key='joint13_footprint_fixture', operations=[
        dict(op='set_parameter', scope='instance', entity_id='pa_ch_00',
             parameter='footprint_width', value=dict(value=301e-6, unit='m')),
        dict(op='set_parameter', scope='instance', entity_id='pa_ch_00',
             parameter='footprint_height', value=dict(value=150e-6, unit='m'))])


def test_typed_instance_revision_preserves_original_and_other_fifteen(project):
    before = deepcopy(project)
    result = subject._joint13_revision(project, request(project))
    assert result['status'] == 'applied'
    candidate = result['project']
    assert project == before and candidate is not project
    assert candidate['revision']['parent_revision_id'] == before['revision']['design_revision_id']
    assert candidate['revision']['design_revision_id'] != before['revision']['design_revision_id']
    assert candidate['history'][:-1] == before['history']
    assert candidate['design']['masters'] == before['design']['masters']
    assert [i for i in candidate['design']['instances'] if i['id'] != 'pa_ch_00'] == [
        i for i in before['design']['instances'] if i['id'] != 'pa_ch_00']
    assert source_input(candidate) != source_input(project)


@pytest.mark.parametrize('mutation', ['master', 'other_instance', 'other_parameter',
                                    'stale_revision', 'unit', 'subgrid', 'extra_field'])
def test_only_explicit_footprint_scope_is_accepted(project, mutation):
    value = request(project); first = value['operations'][0]
    if mutation == 'master': first['scope'] = 'master'
    elif mutation == 'other_instance': first['entity_id'] = 'pa_ch_01'
    elif mutation == 'other_parameter': first['parameter'] = 'gain_dB'
    elif mutation == 'stale_revision': value['expected_revision_id'] = 'rev_9999'
    elif mutation == 'unit': first['value']['unit'] = 'um'
    elif mutation == 'subgrid': first['value']['value'] += .001e-6
    else: value['enlarge_automatically'] = True
    before = deepcopy(project)
    with pytest.raises(ValueError): subject._joint13_revision(project, value)
    assert project == before


def test_core_parent_rejection_is_retained_and_never_bypassed(project, monkeypatch):
    rejected = dict(status='rejected', issues=[dict(code='PARENT_CORRIDOR_BLOCKED')])
    monkeypatch.setattr(subject.rfdesign, 'apply_transaction', lambda *a: deepcopy(rejected))
    assert subject._joint13_revision(project, request(project)) == rejected


def test_original_reservation_is_always_first_and_success_does_not_enlarge(project, monkeypatch):
    calls = []
    def plan(parts, **kwargs):
        calls.append(kwargs)
        return dict(status='placed_unrouted_bias_feeds', placements={})
    monkeypatch.setattr(subject, '_joint13_pack', plan)
    monkeypatch.setattr(subject, '_joint13_revision', lambda *a: pytest.fail('Unnecessary revision'))
    before = deepcopy(project)
    result = subject._joint13_attempts(project, {}, footprint_request=request(project))
    assert len(calls) == 1 and len(result['attempts']) == 1
    assert result['project'] == project == before and result['transaction'] is None


def test_new_revision_cannot_inherit_previous_native_or_rf_acceptance(project, monkeypatch):
    calls = []
    def plan(parts, **kwargs):
        calls.append(kwargs)
        return dict(status='blocked_no_fit' if len(calls) == 1 else 'placed_unrouted_bias_feeds', placements={})
    monkeypatch.setattr(subject, '_joint13_pack', plan)
    result = subject._joint13_attempts(project, {}, footprint_request=request(project))
    assert len(calls) == 2
    assert result['project']['revision']['design_revision_id'] != project['revision']['design_revision_id']
    assert result['source_input'] == source_input(result['project'])
    assert result['historical_native_verdict_reused'] is False
    assert result['native_execution'] == 'not_dispatched' and result['process_drc'] == 'not_executed'
    assert result['parent_transform'] is None
    assert all(result[k] is False for k in ('adopted', 'physical_qualified', 'rf_qualified'))
    assert result['circuit_lowering'] == 'BLOCKED_MISSING_EXTRACTED_SPIRAL_IMPEDANCE'


def test_blocked_original_without_explicit_choice_stays_blocked(project, monkeypatch):
    monkeypatch.setattr(subject, '_joint13_pack', lambda *a, **k: dict(status='blocked_no_fit', placements={}))
    result = subject._joint13_attempts(project, {})
    assert result['placement']['status'] == 'blocked_no_fit'
    assert len(result['attempts']) == 1 and result['transaction'] is None


def synthetic_parts():
    import pya
    parts = {key: pya.Region(pya.Box(0, 0, 10, 10)) for key in subject.JOINT_IDS}
    placements = {key: dict(rotation_deg=0, mirror=False, translation_dbu=[n*20, 0])
                  for n, key in enumerate(sorted(parts))}
    return parts, placements


@pytest.mark.parametrize('mutation', ['overlap', 'marker', 'out_of_extent', 'missing', 'mirror', 'fractional'])
def test_full_mask_replay_rejects_bad_source_or_transform(mutation):
    import pya
    parts, placements = synthetic_parts()
    subject._joint13_check(parts, placements, 300, 20, 5)  # Positive baseline first.
    key = sorted(parts)[0]
    if mutation == 'overlap': placements[sorted(parts)[1]]['translation_dbu'] = [0, 0]
    elif mutation == 'marker': parts[key] += pya.Region(pya.Box(0, 0, 35, 10))
    elif mutation == 'out_of_extent': placements[key]['translation_dbu'] = [-1, 0]
    elif mutation == 'missing': del parts[key]
    elif mutation == 'mirror': placements[key]['mirror'] = True
    else: placements[key]['translation_dbu'][0] = .1
    with pytest.raises(ValueError): subject._joint13_check(parts, placements, 300, 20, 5)


def test_native_legacy_admission_does_not_accept_joint_source():
    # New source must not accidentally enter the unchanged native constructor.
    with pytest.raises(ValueError, match='native-bound'):
        subject._native_options(dict(schema=subject.SCHEMA, version=subject.JOINT_VERSION))


def test_optional_cancellation_leaves_legacy_default_results_exact():
    import pya
    from metaclaw_solvers.rfic_array import amplifier_bias_feed as legacy
    original = pya.Region(pya.Box(0, 0, 10, 10))
    parts = {'new': pya.Region(pya.Box(0, 0, 5, 5))}
    for policy in (legacy.LEGACY_PLACEMENT_POLICY, legacy.PLACEMENT_POLICY):
        kwargs = dict(width=50, height=30, gap=2, policy_version=policy)
        expected = legacy.place_fixed(original, parts, **kwargs)
        assert subject.place_fixed(original, parts, **kwargs) == expected
        assert subject.place_fixed(original, parts, cancelled=lambda: False, **kwargs) == expected


def test_cancellation_after_candidate_discovery_cannot_publish_placement(monkeypatch):
    import pya
    stopped = [False]
    original = pya.Region(pya.Box(0, 0, 10, 10))
    def discover(*args, **kwargs):
        stopped[0] = True
        return [(20, 0)], dict(bbox_candidates=1, polygon_candidates=0)
    monkeypatch.setattr(subject, '_translation_candidates', discover)
    with pytest.raises(KeyboardInterrupt):
        subject.place_fixed(original, {'new': pya.Region(pya.Box(0, 0, 5, 5))},
                            width=50, height=30, gap=2, cancelled=lambda: stopped[0])


def test_publication_source_reader_uses_captured_bytes_even_during_transient_live_change(tmp_path):
    from types import SimpleNamespace
    path = tmp_path/'project.json'; path.write_bytes(b'captured project')
    owner = SimpleNamespace(check=lambda: None, _witness=SimpleNamespace(files={path: b'captured project'}))
    path.write_bytes(b'foreign live bytes')
    try:
        assert subject._joint13_captured(owner, path) == b'captured project'
    finally:
        path.write_bytes(b'captured project')
    with pytest.raises(ValueError, match='absent'):
        subject._joint13_captured(owner, tmp_path/'foreign-project.json')


def gds_fixture(tmp_path):
    import pya
    layout = pya.Layout(); layout.dbu = .005
    top = layout.create_cell(subject.base.source.TOP)
    parts, placements = synthetic_parts()
    for identity in sorted(parts):
        cell = layout.create_cell(identity)
        cell.shapes(layout.layer(8, 0)).insert(pya.Box(0, 0, 10, 10))
        cell.shapes(layout.layer(8, 2)).insert(pya.Text(identity, pya.Trans(2, 2)))
        top.insert(pya.CellInstArray(cell.cell_index(), pya.Trans(*placements[identity]['translation_dbu'])))
    # This boundary uses the real5um exclusion (1000DBU), not the small synthetic
    # spacing used by the separate integer-unit pairwise test above.
    top.clear_insts()
    for n, identity in enumerate(sorted(parts)):
        placements[identity]['translation_dbu'] = [n*1020, 0]
        top.insert(pya.CellInstArray(layout.cell(identity).cell_index(), pya.Trans(n*1020, 0)))
    record = dict(dbu_um=.005, reservation_size_dbu=[14000, 2000],
                  placement=dict(placements=placements), terminals=[])
    path = tmp_path/'joint.gds'; layout.write(str(path))
    subject._joint13_reopen_gds(path, layout, record)  # Actual helper positive first.
    return path, layout, record


@pytest.mark.parametrize('mutation', ['mask', 'text', 'transform', 'unknown_occurrence', 'extra_top', 'grid'])
def test_full_gds_reopen_rejects_changed_material_hierarchy_and_grid(tmp_path, mutation):
    import pya
    path, expected, record = gds_fixture(tmp_path)
    actual = pya.Layout(); actual.read(str(path)); top = actual.cell(subject.base.source.TOP)
    first = actual.cell(sorted(subject.JOINT_IDS)[0])
    if mutation == 'mask': first.shapes(actual.layer(8, 0)).insert(pya.Box(10, 0, 11, 10))
    elif mutation == 'text': first.shapes(actual.layer(8, 2)).insert(pya.Text('foreign', pya.Trans()))
    elif mutation == 'transform': next(top.each_inst()).transform(pya.Trans(1, 0))
    elif mutation == 'unknown_occurrence':
        cell = actual.create_cell('foreign'); cell.shapes(actual.layer(8, 0)).insert(pya.Box(0, 0, 1, 1))
        top.insert(pya.CellInstArray(cell.cell_index(), pya.Trans()))
    elif mutation == 'extra_top': actual.create_cell('foreign_top')
    else: actual.dbu = .001
    actual.write(str(path))
    with pytest.raises(ValueError): subject._joint13_reopen_gds(path, expected, record)


@pytest.mark.parametrize('mutation', ['record', 'revision', 'original_project', 'historical_circuit', 'old_native_claim', 'extra_file'])
def test_reopen_compares_exact_project_source_and_never_promotes_prior_proof(tmp_path, mutation):
    from metaclaw_core import yaml_io
    import json
    record = dict(schema=subject.SCHEMA, version=subject.JOINT_VERSION, physical_candidate_fit=False,
                  source_binding={'design_revision_id': 'rev_0009'}, historical_native_verdict_reused=False)
    project = {'revision': {'design_revision_id': 'rev_0009'}}
    original = b'original rev8 bytes'; circuit = b'unchanged historical circuit\r\n'
    (tmp_path/'source-project.json').write_bytes(original)
    (tmp_path/'project.json').write_text(json.dumps(project), encoding='utf-8')
    (tmp_path/'historical-intended.sp').write_bytes(circuit)
    yaml_io.write_yaml(tmp_path/subject.JOINT_FILE, record)
    subject._joint13_reopen(tmp_path, record, None, original, project, circuit)
    if mutation in ('record', 'old_native_claim'):
        changed = deepcopy(record)
        if mutation == 'record': changed['source_binding']['design_revision_id'] = 'rev_0008'
        else: changed['historical_native_verdict_reused'] = True
        yaml_io.write_yaml(tmp_path/subject.JOINT_FILE, changed, overwrite=True)
    elif mutation == 'revision': (tmp_path/'project.json').write_text('{}', encoding='utf-8')
    elif mutation == 'original_project': (tmp_path/'source-project.json').write_bytes(b'changed original')
    elif mutation == 'historical_circuit': (tmp_path/'historical-intended.sp').write_bytes(b'new circuit')
    else: (tmp_path/'native-PASS.yaml').write_bytes(b'status: PASS')
    with pytest.raises(ValueError): subject._joint13_reopen(tmp_path, record, None, original, project, circuit)


@pytest.mark.parametrize('mutation', ['revision', 'project_id', 'architecture', 'source_input', 'artifact_reuse', 'failed_ancestor'])
def test_real_render_prefix_requires_source_identity_and_independent_ancestor_before_packing(tmp_path, monkeypatch, project, mutation):
    """Native IO is synthetic; the render's actual identity/input gates are real."""
    import json
    from types import SimpleNamespace
    from metaclaw_solvers.rfic_array import amplifier_matching_layout as matching
    from metaclaw_solvers.rfic_array import amplifier_two_stage_physical as physical
    root = tmp_path/'selected'; root.mkdir()
    readback = tmp_path/'readback'; readback.mkdir()
    source_root = tmp_path/'original'; source_root.mkdir()
    captured = deepcopy(project)
    binding = subject._joint13_binding(project)
    parent = dict(version=matching.FINITE_COLLECTOR_VERSION, status='screened_selected_matching',
                  omit_via1=False, artifact_id='selected_parent', selected_request={'development_artifact_id':'selected_circuit'})
    original = dict(artifact_id='original_ten', source_binding=binding, source_geometry_root=str(source_root))
    source_projection = dict(source_input=source_input(project))
    if mutation == 'revision': captured['revision']['design_revision_id'] = 'rev_9999'
    elif mutation == 'project_id': captured['project_id'] = 'foreign_project'
    elif mutation == 'architecture': captured['architecture'] = 'single_die_aip'
    elif mutation == 'source_input': source_projection['source_input']['masters'] = {}
    files = {source_root/'project.json': json.dumps(captured).encode(),
             source_root/'process-geometry.json': json.dumps(source_projection).encode()}
    witness = SimpleNamespace(files=files)
    calls = []
    def admit(*args, **kwargs):
        calls.append('actual_parent_boundary')
        if mutation == 'failed_ancestor': raise ValueError('Native ancestor/control mismatch')
        return {'historical_only':True}
    owner = SimpleNamespace(check=lambda: None, verify=lambda value: deepcopy(parent),
                            inspect_native=lambda *a: None, _witness=witness, _source=(original, {}, witness, None, None, None))
    monkeypatch.setattr(subject, '_admit_matching_parent_current', admit)
    monkeypatch.setattr(physical, '_matching_projection_current', lambda *a: {})
    monkeypatch.setattr(subject, '_joint13_attempts', lambda *a, **k: pytest.fail('Identity error reached packing'))
    with pytest.raises(ValueError):
        subject._joint13_render(owner, root, readback,
            artifact_id='selected_parent' if mutation == 'artifact_reuse' else 'fresh_joint_candidate')
    assert calls == ['actual_parent_boundary']
