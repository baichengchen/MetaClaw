"""Model-status mutation controls for the fixed R1 runner."""
import numpy as np

from metaclaw_solvers.circuit_engine.gates_r1 import bias_fixture_matches, hicum_remains_excluded
from metaclaw_solvers.circuit_engine.gate_artifacts import check


def test_model_status_current_and_missing_ac_mutations_fail_gate():
    row = {'status': 'verified', 'measured_voltage_source_current_a': -1e-3}
    current, ac = -1e-3, np.array([1e-4+2e-5j], dtype=np.complex128)
    assert bias_fixture_matches(row, current, ac)
    for changed, dc, spectrum in [({**row, 'status': 'experimental'}, current, ac),
                                  (row, current*1.01, ac), (row, current, []),
                                  (row, current, [0j]), (row, current, [complex('nan')])]:
        value = bias_fixture_matches(changed, dc, spectrum)
        assert check('r1.model_status_recorded', value, 'bool', True, 'negative control')['status'] == 'fail'


def test_hicum_ignored_parameters_cannot_be_promoted():
    row = {'status': 'experimental', 'ignored_parameters': ['kavl']}
    assert hicum_remains_excluded(row)
    assert not hicum_remains_excluded({**row, 'status': 'verified'})
