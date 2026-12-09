"""Exact source quantities must not turn representational underflow into zero."""
import pytest
from metaclaw_core.aedt_edit.modal_sources import quantity


@pytest.mark.parametrize('text', ['1e-999W', '1e309W', 'NaNW', '1Wjunk', '1W+0W'])
def test_invalid_native_quantity_refused(text):
    with pytest.raises(ValueError):
        quantity(text, 'W')


def test_exact_native_physical_value_survives_decimal_formatting():
    assert quantity('1.000e0W', 'W') == 1.
    assert quantity('-0.000W', 'W') == 0.
    assert quantity('1e-300W', 'W') == 1e-300
