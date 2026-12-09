"""Native Modal06 saved60000000000Hz is exactly60GHz, without a tolerance.

The serialization witness is from the original unchanged native checkpoint:
tmp/modal06/case-A/checkpoints/pre-solve.aedt, Frequency line2029. The tiny
synthetic container below exercises only the pure setup quantity consumer.
It is not a geometry/native execution fixture and needs no ignored task files.
"""
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_modal_receipts as r


def saved(frequency):
    return ("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n"
        "$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n$begin 'modal60A'\n"
        f"Frequency='{frequency}'\nMaxDeltaS=0.005\nMaximumPasses=12\nMinimumPasses=3\n"
        "MinimumConvergedPasses=2\nPercentRefinement=20\nBasisOrder=1\n"
        "$end 'modal60A'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n"
        "$begin 'MeshSetup'\n$begin 'MeshOperations'\n$end 'MeshOperations'\n$end 'MeshSetup'\n"
        "$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode()


@pytest.mark.parametrize('value',['60000000000Hz','60GHz','60000MHz','60000000kHz','6.0e10 Hz'])
def test_exact_equivalent_native_frequency_units(value):
    assert r.saved_project(saved(value),{'construction':{'saved_mesh_verification':{'operations':[]}}},'A')


@pytest.mark.parametrize('value',['60000000001Hz','59999999999.999Hz','60MHz','60ghz','60','NaNHz','infGHz','-60GHz','0Hz'])
def test_wrong_native_frequency_or_units_refused(value):
    with pytest.raises(ValueError):r.saved_project(saved(value),{'construction':{'saved_mesh_verification':{'operations':[]}}},'A')
