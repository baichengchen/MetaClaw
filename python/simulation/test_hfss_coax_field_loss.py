"""No-launch source/export contracts; stubbed exports are not native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import pytest
from simulation.adapters.hfss_construction import coax_field_loss as helper, quantities


@pytest.fixture
def scratch():
    root = Path(__file__).parents[2]/'tmp'
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-field-loss-', dir=root) as directory:
        yield Path(directory)


def drive():
    return {'role': 'quadrature_fixture', 'incident_wave_sqrt_w': [
        {'re': 0.7071067811865476, 'im': 0.}, {'re': 0., 'im': 0.7071067811865476}],
        'port_powers_w': [.5, .5], 'port_phases_deg': [0., 90.]}


def records():
    return [{'excitation_id': 'P1', 'boundary_name': 'In', 'readback_verified': True},
            {'excitation_id': 'P2', 'boundary_name': 'Out', 'readback_verified': True}]


class Native:
    def __init__(self):
        self.names = ['Out', 'In']
        self.modes = ['1', 1]
        self.powers = ['500mW', '.5W']
        self.phases = ['1.5707963267948966rad', '0deg']
        self.post = True
        self.ranges = ['2GHz', '4000MHz']
        self.has_fields = True
        self.losses = ['2mW', '0.003W']
        self.loss_count = 0
        self.calls = []
    def GetAllSources(self): return self.names
    def GetAllSourceModes(self): return self.modes
    def GetAllSourceMagnitudes(self): return self.powers
    def GetAllSourcePhases(self): return self.phases
    def GetExcitationScaling(self, port, mode):
        assert port in self.names and mode == 1
        return ['native-parameter-name', 'native-parameter-value']
    def GetIncludePortPostProcessing(self): return self.post
    def GetValidISolutionList(self, include_empty):
        assert include_empty is False
        return ['coax_full_network:ObservationFields']
    def HasFields(self, solution, variation):
        assert solution == 'coax_full_network:ObservationFields' and variation == ''
        return self.has_fields
    def GetSolveRangeInfo(self, solution, saved_fields_only):
        assert solution == 'coax_full_network:ObservationFields' and saved_fields_only is True
        return self.ranges
    def CalcStack(self, operation): self.calls.append(('stack', operation))
    def EnterQty(self, value): self.calls.append(('quantity', value))
    def CalcOp(self, value): self.calls.append(('operation', value))
    def EnterSurf(self, value): self.calls.append(('surface', value))
    def ExportToFile(self, path, points, solution, intrinsics, options):
        assert Path(points).read_text().startswith('Unit=meter\n')
        self.calls.append(('raw-field', intrinsics, options))
        Path(path).write_text('Stub raw export. This is not native field evidence.\n')
    def CalculatorWrite(self, path, solution, intrinsics):
        Path(path).write_text('native integral header\n'+self.losses[self.loss_count]+'\n')
        self.loss_count += 1


def app(native):
    def edit(assigned, **options):
        native.calls.append(('sources', assigned, options))
        assert options == {'include_port_post_processing': True,
            'max_available_power': None, 'use_incident_voltage': False}
        return True
    def forbidden(*args, **kwargs):
        raise AssertionError('No native solve, mesh or construction is allowed')
    return SimpleNamespace(osolution=native, edit_sources=edit,
        odesign=SimpleNamespace(GetNominalVariation=lambda: '', GetModule=lambda name: native),
        analyze=forbidden, analyze_setup=forbidden, create_setup=forbidden, mesh=forbidden)


def test_coherent_source_has_complete_independent_native_readback_and_equivalent_units():
    native = Native()
    receipt = helper.apply_and_observe_source(app(native), records(), drive(), quantities=quantities)
    assert receipt['verified'] and receipt['physical_qualified'] is False
    assert receipt['actual']['names'] == ['Out', 'In']
    assert set(receipt['assigned_complete_roster']) == {'In:1', 'Out:1'}
    assert receipt['excitation_scaling_raw']['P1'] == ['native-parameter-name', 'native-parameter-value']


@pytest.mark.parametrize('field,value', [
    ('powers', ['500mW', '.500001W']), ('powers', ['nanW', '.5W']),
    ('powers', ['1e-999W', '.5W']), ('phases', ['90.000001deg', '0deg']),
    ('phases', ['nanrad', '0deg']), ('modes', [1.1, 1]), ('names', ['In', 'Foreign']),
    ('post', False)])
def test_changed_nonfinite_underflow_or_foreign_source_refuses_with_raw_getters_retained(scratch, field, value):
    native = Native(); setattr(native, field, value)
    raw = scratch/'events.jsonl'
    with pytest.raises(ValueError):
        helper.apply_and_observe_source(app(native), records(), drive(), quantities=quantities, raw_events_path=raw)
    assert raw.is_file() and 'actual_source_getters' in raw.read_text()


def test_saved_frequency_is_actual_unit_aware_and_one_hz_change_or_bad_native_roster_refuses():
    native = Native()
    result = helper.observe_saved_frequency(app(native), 'coax_full_network : ObservationFields', 2e9, quantities=quantities)
    assert result['matched_frequency'] == '2GHz'
    with pytest.raises(ValueError):
        helper.observe_saved_frequency(app(native), 'coax_full_network : ObservationFields', 2e9+1, quantities=quantities)
    for value in ['nanHz', '1e-999Hz', '2']:
        native.ranges = ['2GHz', value]
        with pytest.raises(ValueError):
            helper.observe_saved_frequency(app(native), 'coax_full_network : ObservationFields', 2e9, quantities=quantities)
    native.ranges = ['2GHz']; native.has_fields = False
    with pytest.raises(ValueError):
        helper.observe_saved_frequency(app(native), 'coax_full_network : ObservationFields', 2e9, quantities=quantities)


@pytest.mark.parametrize('ranges', [
    ['2000000000', '4000000000'], [2e9, 4e9],
    ['2GHz', 'nanHz'], ['2GHz', '1e-999Hz'], [], None])
def test_saved_frequency_unknown_units_shape_and_invalid_values_preserve_exact_getter_before_refusal(scratch, ranges):
    # Synthetic refusal cases, not a reconstruction of the unretained native
    # acquisition02 return value. No absent-unit storage context is invented.
    native = Native(); native.ranges = ranges
    raw = scratch/'frequency-getters.jsonl'
    with pytest.raises((ValueError, TypeError)):
        helper.observe_saved_frequency(app(native), 'coax_full_network : ObservationFields', 2e9,
            quantities=quantities, raw_events_path=raw)
    events = [json.loads(line) for line in raw.read_text().splitlines()]
    assert [v['method'] for v in events] == [
        'GetValidISolutionList', 'GetNominalVariation', 'HasFields', 'GetSolveRangeInfo']
    actual = events[-1]
    assert actual['argument_representations'] == ["'coax_full_network:ObservationFields'", 'True']
    assert actual['return_representation'] == repr(ranges)
    assert actual['return_type'] == type(ranges).__module__+'.'+type(ranges).__qualname__


def roster_stub():
    # Schema fixture for Python file orchestration only. Rust independently
    # recomputes every actual coordinate/group and would reject these zeros.
    return {'schema': 'metaclaw.coax-field-loss-reference-operation/1',
        'physical_qualified': False, 'native_authority_verified': False,
        'result': {'points_m': [[0., 0., 0.]]*384, 'groups': [{}]*8}}


def test_stubbed_export_retains_every_raw_average_loss_without_half_and_never_solves(scratch):
    native = Native()
    result = helper.export_pattern(app(native), records(), {'inner_conductor': 'Inner', 'outer_conductor': 'Outer'},
        drive(), 'coax_full_network : ObservationFields', 2e9, roster_stub(), scratch/'export', quantities=quantities)
    assert len(result['channels']) == 12 and len(result['conductor_losses']) == 2
    assert [v['raw_scalar'] for v in result['conductor_losses']] == ['2mW', '0.003W']
    assert result['physical_qualified'] is False
    assert (scratch/'export/raw-pattern.json').is_file()
    assert native.loss_count == 2


def test_bad_native_loss_is_retained_before_semantic_refusal(scratch):
    native = Native(); native.losses = ['nanW', '0.003W']
    with pytest.raises(ValueError):
        helper.export_pattern(app(native), records(), {'inner_conductor': 'Inner', 'outer_conductor': 'Outer'},
            drive(), 'coax_full_network : ObservationFields', 2e9, roster_stub(), scratch/'export', quantities=quantities)
    raw = json.loads((scratch/'export/raw-pattern.json').read_text())
    assert raw['conductor_losses'][0]['raw_scalar'] == 'nanW'
    assert raw['physical_qualified'] is False
