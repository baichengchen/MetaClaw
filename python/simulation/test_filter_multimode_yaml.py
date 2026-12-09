"""Formatting/identity compatibility only; no native/calibration execution."""
from copy import deepcopy

import pytest

from filterlib.demo_multimode_filter import default_spec, deterministic_calibration_fixture
from filterlib.multimode import predict_modal_coupling, CalibrationError
from filterlib.multimode_legacy import original_identity
from filterlib.artifact_io import ENCODING


def test_original_calibration_remains_read_only_and_cannot_be_relabeled():
    current = deterministic_calibration_fixture(default_spec(), 20.0)
    original = deepcopy(current)
    original['schema'] = 'metaclaw.multimode-calibration/1.0'
    original.pop('encoding')
    original.pop('calibration_sha256')
    original['calibration_sha256'] = original_identity(original)
    before = deepcopy(original)
    assert predict_modal_coupling(original, .55) == pytest.approx(predict_modal_coupling(current, .55))
    assert original == before
    original['schema'] = current['schema']
    original['encoding'] = ENCODING
    with pytest.raises(CalibrationError, match='content'):
        predict_modal_coupling(original, .55)
