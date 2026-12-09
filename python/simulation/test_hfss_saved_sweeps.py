"""Independent saved native sweep range/count/storage checks, without AEDT."""
from copy import deepcopy
import pytest

from simulation.adapters.hfss_construction.setups import verify_saved_setups


def records(points=False):
    sweep = dict(study_id='RF', setup='RF', name='Band', unit='GHz',
        start_frequency=77., stop_frequency=85., points=81, sweep_type='Discrete',
        save_fields=True, save_rad_fields=False)
    if points:
        sweep = {key: value for key, value in sweep.items() if key not in {'start_frequency', 'stop_frequency'}}
        sweep.update(unit='Hz', points=3, frequencies_hz=[77e9, 80e9, 85e9])
    return [dict(setup='RF', frequency_expression='80GHz', setup_policy={'expected_props': {}},
                 frequency_sweeps=[sweep])]


def saved(*, props=None, subranges='', extra='', name='Band'):
    fields = dict(IsEnabled='true', Type="'Discrete'", RangeType="'LinearCount'",
                  RangeStart="'77000MHz'", RangeEnd="'85.00000000000001GHz'", RangeCount='81.0',
                  SaveFields='true', SaveRadFields='false')
    fields.update(props or {})
    content = ''.join(key+'='+value+'\n' for key,value in fields.items() if value is not None)
    return ("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n"
        "$begin 'SolveSetups'\n$begin 'RF'\nFrequency='80GHz'\n$begin 'Sweeps'\n$begin '"+name+"'\n"+
        content+subranges+extra+"$end '"+name+"'\n$end 'Sweeps'\n$end 'RF'\n$end 'SolveSetups'\n"
        "$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode()


def test_saved_sweep_all_properties_with_format_units_and_roundoff(tmp_path):
    path = tmp_path/'native.aedt'; path.write_bytes(saved()+b'\x00\xffopaque appendix')
    proof = verify_saved_setups(path, records())
    row = proof['setups'][0]['frequency_sweeps'][0]
    assert row['verified'] and row['source']['points'] == 81
    assert row['saved_props']['RangeStart'] == '77000MHz'
    assert row['native_reopen_verified'] is False


def test_valid_opaque_cdata_cannot_supply_or_disturb_study_properties(tmp_path):
    opaque = (b"$begin_cdata$\n$begin 'Other'\nRangeStart='99GHz'\n$end 'Wrong'\n$end_cdata$\n")
    payload = saved().replace(b"$begin 'AnalysisSetup'", opaque+b"$begin 'AnalysisSetup'")
    payload = payload.replace(b"$end 'Band'", opaque+b"$end 'Band'")
    path = tmp_path/'native.aedt'; path.write_bytes(payload)
    assert verify_saved_setups(path, records())['verified']


@pytest.mark.parametrize('props', [
    {'RangeStart': "'77.00001GHz'"}, {'RangeEnd': "'84GHz'"}, {'RangeCount': '80'},
    {'RangeCount': '81.1'}, {'Type': "'Fast'"}, {'RangeType': "'LinearStep'"},
    {'SaveFields': 'false'}, {'SaveRadFields': 'true'}, {'IsEnabled': 'false'},
    {'SaveFields': '1'}, {'SaveRadFields': None}, {'RangeStart': "'77mm'"},
    {'RangeStart': "'NaNGHz'"}, {'RangeEnd': "'1e309GHz'"}, {'RangeCount': 'true'},
])
def test_changed_native_sweep_properties_fail(tmp_path, props):
    path = tmp_path/'native.aedt'; path.write_bytes(saved(props=props))
    with pytest.raises(RuntimeError, match='sweep'):
        verify_saved_setups(path, records())


def test_duplicate_name_property_and_unexpected_subrange_fail(tmp_path):
    path = tmp_path/'native.aedt'
    for payload in [saved(name='Other'), saved(extra='RangeStart=\'77GHz\'\n'),
                    saved(subranges="$begin 'SweepRanges'\n$begin 'Subrange'\nRangeStart='90GHz'\n$end 'Subrange'\n$end 'SweepRanges'\n")]:
        path.write_bytes(payload)
        with pytest.raises(RuntimeError): verify_saved_setups(path, records())


def point_subrange(value, *, field='false', kind='SinglePoints'):
    return ("$begin 'Subrange'\nRangeType='"+kind+"'\nRangeStart='"+value+"GHz'\nRangeEnd='"+value+
            "GHz'\nSaveSingleField="+field+"\n$end 'Subrange'\n")


@pytest.mark.parametrize('defect', ['none', 'order', 'missing', 'extra', 'field', 'kind', 'first', 'source_count'])
def test_ordered_single_point_sweep_is_complete_and_exact(tmp_path, defect):
    values = ['80', '85']
    if defect == 'order': values.reverse()
    if defect == 'missing': values.pop()
    if defect == 'extra': values.append('90')
    subranges = ''.join(point_subrange(value, field='true' if defect == 'field' else 'false',
        kind='LinearCount' if defect == 'kind' else 'SinglePoints') for value in values)
    props = dict(RangeType="'SinglePoints'", RangeEnd="'77GHz'", SaveSingleField='false')
    if defect == 'first': props['RangeStart'] = "'76GHz'"
    path = tmp_path/'native.aedt'
    path.write_bytes(saved(props=props, subranges="$begin 'SweepRanges'\n"+subranges+"$end 'SweepRanges'\n"))
    source = records(points=True)
    if defect == 'source_count': source[0]['frequency_sweeps'][0]['points'] = 4
    if defect == 'none':
        assert verify_saved_setups(path, source)['setups'][0]['frequency_sweeps'][0]['verified']
    else:
        with pytest.raises(RuntimeError): verify_saved_setups(path, source)


def test_reopen_gate_runs_saved_study_check_without_native_calls(tmp_path, monkeypatch):
    # The public preparation lifecycle's fake-native suite separately proves
    # ownership/reopen/cleanup. This checks source declarations do not mutate.
    source = records(); before = deepcopy(source)
    path = tmp_path/'native.aedt'; path.write_bytes(saved())
    verify_saved_setups(path, source)
    assert source == before


def test_parameterized_setup_frequency_remains_an_exact_dependency(tmp_path):
    source = records(); source[0]['frequency_expression'] = 'infill_frequency'
    source[0]['frequency_parameterized'] = True
    path = tmp_path/'native.aedt'
    path.write_bytes(saved().replace(b"Frequency='80GHz'", b"Frequency='infill_frequency'"))
    assert verify_saved_setups(path, source)['verified']
    path.write_bytes(saved())
    with pytest.raises(RuntimeError, match='property mismatch'):
        verify_saved_setups(path, source)
