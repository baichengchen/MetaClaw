"""TOML changes remain bounded previews; geometry arithmetic is deterministic."""
from copy import deepcopy
import json
from threading import BoundedSemaphore, Event
import tomllib
from unittest.mock import Mock

import pytest

from metaclaw_core.llm_response import render_toml, TOML_RESPONSE_INSTRUCTIONS
from metaclaw_solvers.witwin_fdtd.studio_contract import default_design, validate_housing_fit
from simulation import antenna_placement as placement
from simulation import runtime_setup


def request():
    return {'prompt': 'Shorten the region to 49.8 mm, keeping other placement settings.', 'design': default_design()}


def proposal(changes=None):
    return {'rationale': 'A shorter region on the current arm.',
            'assumptions': ['The asset scale is inferred; physical fit still needs review.'],
            'placement': {'length_mm': 49.8} if changes is None else changes}


def test_selected_template_tool_receives_toml_without_centerline_coordinates(monkeypatch):
    from simulation import llm_handler
    payload = request(); before = deepcopy(payload)
    def actual_dispatch(tool, prompt, system, *, timeout_seconds):
        assert tool == 'antenna' and 0 < timeout_seconds <= 60
        context = tomllib.loads(prompt)
        assert context['request'] == payload['prompt']
        assert context['scene']['board'] == before['design']['board']
        assert context['scene']['asset'] == before['design']['asset']
        assert context['scene']['placement']['surface_clearance_mm'] == 0
        assert context['constraints']['fixed_faces']['left']['assumed']
        assert context['initial_proposal']['surface_clearance_mm'] == 0
        assert 'normal_mm' not in prompt and 'center_mm' not in prompt
        assert 'search' not in context['scene'] and 'Return one TOML document' in system
        assert system.startswith(TOML_RESPONSE_INSTRUCTIONS)
        assert 'ALWAYS required BEFORE [placement]' in system
        return render_toml(proposal())
    monkeypatch.setattr(llm_handler, 'call_tool_llm_template', actual_dispatch)
    result = placement.propose_placement(payload)
    assert result['success'] and result['placement'] == {**before['design']['placement'], 'length_mm': 49.8}
    assert payload == before


@pytest.mark.parametrize('mutation', [
    lambda p: p.update(provider='ollama'), lambda p: p.update(prompt=''), lambda p: p.update(prompt='x'*4001),
    lambda p: p['design'].update(asset=None),
    lambda p: p['design']['asset'].update(model_url='https://unrelated.invalid/model'),
    lambda p: p['design']['asset'].update(scale_mm_per_unit=1),
    lambda p: p['design']['asset']['material'].update(assumed=False),
    lambda p: p['design']['board'].update(source_url='https://unrelated.invalid/material'),
    lambda p: p['design']['board'].update(reference_frequency_ghz=2.4),
    lambda p: p['design']['board'].update(kind='rigid'),
    lambda p: p['design']['grid'].update(pitch_mm=True),
])
def test_invalid_input_never_calls_model(mutation):
    payload = request(); mutation(payload); caller = Mock()
    assert placement.propose_placement(payload, caller=caller)['code'] == 'placement_input_invalid'
    caller.assert_not_called()


def test_asset_only_initial_design_uses_canonical_left_contact():
    payload = request(); payload['design'].update(placement=None, board=None, feed=None)
    result = placement.propose_placement(payload, caller=lambda *_: render_toml(proposal({})))
    assert result['success'] and result['placement']['temple'] == 'left'
    assert result['placement']['length_mm'] == 60
    assert result['placement']['normal_mm'] == pytest.approx(1.5471435, abs=1e-12)
    assert placement.placement_surface_clearance(result['placement']) == 0


@pytest.mark.parametrize('prompt', ['Make this antenna 50 × 9.6 mm.', 'Resize the region to 5 cm by 0.96 cm.'])
def test_explicit_off_grid_pair_is_retryable_and_not_silently_rounded(prompt):
    payload = request(); payload['prompt'] = prompt; before = deepcopy(payload); caller = Mock()
    result = placement.propose_placement(payload, caller=caller)
    assert result['code'] == 'placement_input_invalid'
    assert '49.8 mm or 50.4 mm' in result['message'] and 'No dimension was rounded' in result['message']
    assert payload == before; caller.assert_not_called()
    payload['prompt'] = 'Use 49.8 × 9.6 mm instead.'
    assert placement.propose_placement(payload, caller=lambda *_: render_toml(proposal()))['success']


def test_multiple_dimension_pairs_are_not_misread_as_one_request():
    payload = request(); payload['prompt'] = 'Resize the 60 × 9.6 mm region to 49.8 × 9.6 mm.'
    caller = Mock(return_value=render_toml(proposal()))
    assert placement.propose_placement(payload, caller=caller)['success'] and caller.call_count == 1


def test_historical_dimensions_do_not_block_a_side_change():
    payload = request()
    payload['prompt'] = 'The old 50 × 10 mm board is too wide; keep this region and switch it to the left arm.'
    caller = Mock(return_value=render_toml(proposal({'temple': 'left'})))
    result = placement.propose_placement(payload, caller=caller)
    assert result['success'] and caller.call_count == 1
    assert result['placement']['length_mm'] == 60 and result['placement']['width_mm'] == 9.6
    assert result['placement']['temple'] == 'left'


@pytest.mark.parametrize('delta,choices', [({'length_mm': 50}, '49.8 mm or 50.4 mm'), ({'width_mm': 9}, '8.4 mm or 9.6 mm')])
def test_semantic_off_grid_response_gets_choices_without_format_retry(delta, choices):
    caller = Mock(return_value=render_toml(proposal(delta)))
    result = placement.propose_placement(request(), caller=caller)
    assert result['code'] == 'placement_response_invalid' and choices in result['message'] and caller.call_count == 1


@pytest.mark.parametrize('side,gap', [('left', 0), ('left', .1), ('right', 0), ('right', .35)])
def test_side_changes_and_clearance_are_computed_not_predicted(side, gap):
    payload = request(); before = deepcopy(payload)
    result = placement.propose_placement(payload, caller=lambda *_: render_toml(proposal({'temple': side, 'surface_clearance_mm': gap})))
    assert result['success']; value = result['placement']
    assert placement.placement_surface_clearance(value) == pytest.approx(gap, abs=1e-12)
    assert value['normal_mm'] == pytest.approx((1.5471435 if side == 'left' else 1.421442)+gap, abs=1e-12)
    assert validate_housing_fit({**payload['design'], 'placement': value})['passed']
    assert {k: v for k, v in value.items() if k not in ('temple', 'normal_mm')} == {k: v for k, v in before['design']['placement'].items() if k not in ('temple', 'normal_mm')}
    assert payload == before


def test_omitted_clearance_survives_side_and_dimension_changes():
    payload = request(); payload['design']['placement'] = placement.with_surface_clearance(payload['design']['placement'], .27)
    original = deepcopy(payload)
    result = placement.propose_placement(payload, caller=lambda *_: render_toml(proposal({'temple': 'left', 'length_mm': 49.8})))
    assert result['success'] and result['placement']['length_mm'] == 49.8
    assert placement.placement_surface_clearance(result['placement']) == pytest.approx(.27, abs=1e-12)
    assert payload == original


@pytest.mark.parametrize('station,angle', [(20, 0), (30, 8), (12, -6)])
def test_clearance_uses_all_corners_after_station_and_rotation_change(station, angle):
    original = default_design()['placement']; original.update(length_mm=12, width_mm=4.8, start_mm=station, rotation_deg=angle, lateral_mm=.1)
    adjusted = placement.with_surface_clearance(original, .3)
    assert placement.placement_surface_clearance(adjusted) == pytest.approx(.3, abs=1e-12)
    assert all(adjusted[key] == original[key] for key in original if key != 'normal_mm')


@pytest.mark.parametrize('changes', [{'width_mm': 12}, {'lateral_mm': 8}, {'surface_clearance_mm': -.1}, {'normal_mm': 0}, {'mapping': 'wrapped'}, {'temple': 'top'}])
def test_invalid_physical_or_internal_changes_are_not_repaired(changes):
    caller = Mock(return_value=render_toml(proposal(changes))); result = placement.propose_placement(request(), caller=caller)
    assert result['code'] == 'placement_response_invalid' and 'no design was changed' in result['message'] and caller.call_count == 1


@pytest.mark.parametrize('field,value', [('start_mm', -1), ('length_mm', 11.99), ('width_mm', 24.01), ('lateral_mm', 12.01), ('rotation_deg', 45.01), ('length_mm', True), ('width_mm', '12 mm')])
def test_change_types_and_limits_are_strict(field, value):
    with pytest.raises(ValueError):
        placement.parse_proposal(render_toml(proposal({field: value})), design=request()['design'])


def test_full_native_placement_validator_retains_temple_endpoints():
    value = default_design()['placement']
    for side, length in placement.TEMPLE_LENGTH_MM.items():
        value.update(temple=side, start_mm=length-60); assert placement.validate_placement(value) == value
        value['start_mm'] += .00001
        with pytest.raises(ValueError, match='extends beyond'):
            placement.validate_placement(value)


@pytest.mark.parametrize('fenced', [False, True])
def test_plain_or_single_toml_fence_is_valid(fenced):
    raw = render_toml(proposal())
    result = placement.parse_proposal('```toml\n'+raw+'```' if fenced else raw, design=request()['design'])
    assert result['placement']['length_mm'] == 49.8


@pytest.mark.parametrize('change', [lambda r: r.pop('placement'), lambda r: r.update(execute=True), lambda r: r.update(assumptions=[]), lambda r: r.update(assumptions=['']), lambda r: r.update(assumptions=['a']*9), lambda r: r.update(rationale=''), lambda r: r.update(rationale='x'*1501)])
def test_invalid_response_schema_does_not_trigger_repair(change):
    value = proposal(); change(value); caller = Mock(return_value=render_toml(value))
    assert placement.propose_placement(request(), caller=caller)['code'] == 'placement_response_invalid' and caller.call_count == 1


def test_one_bounded_format_repair_reuses_context_without_echoing_bad_output():
    caller = Mock(side_effect=['rationale = "unterminated private text', render_toml(proposal())])
    assert placement.propose_placement(request(), caller=caller)['success'] and caller.call_count == 2
    first, second = caller.call_args_list
    assert first.args[0] == second.args[0] and 'private text' not in second.args[0] and 'final format correction' in second.args[1]


@pytest.mark.parametrize('missing', [('rationale',), ('assumptions',), ('rationale', 'assumptions')])
def test_missing_root_metadata_gets_one_complete_document_repair(missing):
    partial = proposal()
    for key in missing:
        partial.pop(key)
    caller = Mock(side_effect=[render_toml(partial), render_toml(proposal())])
    assert placement.propose_placement(request(), caller=caller)['success'] and caller.call_count == 2
    assert 'ALL required root keys rationale and assumptions BEFORE [placement]' in caller.call_args.args[1]
    partial_caller = Mock(return_value=render_toml(partial))
    assert placement.propose_placement(request(), caller=partial_caller)['code'] == 'placement_response_invalid'
    assert partial_caller.call_count == 2


@pytest.mark.parametrize('partial', [
    {'placement': {'length_mm': 50}}, {'placement': {'lateral_mm': 8}},
    {'placement': {'length_mm': True}}, {'placement': {'length_mm': 49.8}, 'command': 'run'},
    {'placement': {'length_mm': 49.8}, 'assumptions': []},
    {'placement': {'length_mm': 49.8}, 'rationale': ''},
])
def test_missing_metadata_does_not_repair_invalid_supplied_semantics(partial):
    caller = Mock(return_value=render_toml(partial))
    assert placement.propose_placement(request(), caller=caller)['code'] == 'placement_response_invalid'
    assert caller.call_count == 1


def test_bad_second_document_stops_and_duplicate_keys_are_not_repaired():
    malformed = Mock(return_value='rationale = "unfinished')
    assert placement.propose_placement(request(), caller=malformed)['code'] == 'placement_response_invalid' and malformed.call_count == 2
    duplicate = Mock(return_value='rationale="a"\nrationale="b"\n')
    assert placement.propose_placement(request(), caller=duplicate)['code'] == 'placement_response_invalid' and duplicate.call_count == 1


@pytest.mark.parametrize('first', ['rationale="unfinished', '[placement]\nlength_mm=49.8\n'])
def test_repair_does_not_receive_a_new_sixty_second_budget(monkeypatch, first):
    clock = iter([100., 101., 145.]); monkeypatch.setattr(placement, 'monotonic', lambda: next(clock))
    bounded = Mock(side_effect=[(first, None), (render_toml(proposal()), None)])
    monkeypatch.setattr(placement, '_call_bounded', bounded)
    assert placement.propose_placement(request(), caller=Mock())['success']
    assert [call.kwargs['timeout_seconds'] for call in bounded.call_args_list] == [59, 15]


@pytest.mark.parametrize('raw,code', [('[No LLM configured] disabled', 'placement_model_required'), ('[Ollama error] private details', 'placement_model_unavailable'), ('[OpenAI error 401] private details', 'placement_model_unavailable')])
def test_provider_failures_are_redacted_and_never_repaired(raw, code):
    caller = Mock(return_value=raw); result = placement.propose_placement(request(), caller=caller)
    assert result['code'] == code and raw not in result['message'] and caller.call_count == 1


def test_provider_truncation_and_exceptions_are_actionable_without_repair():
    from simulation.llm_handler import TemplateLLMResponseIncomplete
    for exception, code in [(TemplateLLMResponseIncomplete('private details'), 'placement_response_incomplete'), (RuntimeError('private details'), 'placement_model_unavailable')]:
        caller = Mock(side_effect=exception); result = placement.propose_placement(request(), caller=caller)
        assert result['code'] == code and 'private details' not in result['message'] and caller.call_count == 1


def test_timed_out_calls_keep_capacity_until_underlying_transport_exits(monkeypatch):
    release, done = Event(), Event(); slots = BoundedSemaphore(1)
    monkeypatch.setattr(placement, '_SLOTS', slots)
    def slow(*_):
        try:
            release.wait(2)
            return render_toml(proposal())
        finally:
            done.set()
    try:
        assert placement._call_bounded(slow, 'request', timeout_seconds=.01) == (None, 'timeout')
        assert placement._call_bounded(slow, 'request', timeout_seconds=.01) == (None, 'busy')
    finally:
        release.set(); assert done.wait(1)
    assert slots.acquire(timeout=1); slots.release()


def test_enabled_antenna_metadata_preserves_existing_disabled_selection(tmp_path):
    tool = next(item for item in runtime_setup.TOOLS if item[0] == 'antenna')
    assert tool[3] is True and tool[4][0][0] == 'witwin_maxwell'
    value = runtime_setup.initial_settings(); value['tools']['antenna'] = {'llm': {'provider': 'none', 'model': ''}, 'solver': 'pngf'}
    location = tmp_path/'runtime-setup.json'; location.write_text(json.dumps(value), encoding='utf-8')
    store = runtime_setup.RuntimeSetupStore(location, lambda: {'providers': []}, lambda: [])
    assert store.read() == value and store.selection('antenna') == {'provider': 'none', 'model': ''}
    assert json.loads(location.read_text(encoding='utf-8')) == value
