"""Native setup containers must retain values without weakening strict leaves."""
import pytest
from simulation.adapters.hfss_construction.batch_worker import atomic_yaml, read_data


def test_native_nested_sequence_values_are_retained(tmp_path):
    class AedtBlockObj(list):
        pass
    target = tmp_path / 'native-report.yaml'
    value = {'setup': AedtBlockObj(['NAME:Setup', ('Frequency:=', '60GHz'),
                                  {'sweep': AedtBlockObj([59e9, 60e9, 61e9])}])}
    atomic_yaml(target, value)
    assert read_data(target) == {'setup': ['NAME:Setup', ['Frequency:=', '60GHz'],
                                          {'sweep': [59e9, 60e9, 61e9]}]}


def test_opaque_native_object_is_not_silently_stringified(tmp_path):
    with pytest.raises((TypeError, ValueError)):
        atomic_yaml(tmp_path / 'native-report.yaml', {'setup': object()})
    assert not (tmp_path / 'native-report.yaml').exists()
