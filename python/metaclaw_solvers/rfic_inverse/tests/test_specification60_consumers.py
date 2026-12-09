"""An edited reporting grid must not silently weaken a saved study's contract."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_inverse.contract60 import frozen_specification, validate_specification
from metaclaw_solvers.rfic_inverse import coupling60, study60
from metaclaw_solvers.rfic_inverse.tests.test_contract60 import scene


@pytest.mark.parametrize('change', ['grid', 'provenance', 'gain', 'timezone'])
def test_same_frozen_specification_is_required_by_study_and_evaluator(change):
    specification=frozen_specification(created_at='2026-09-26T20:11:10Z')
    if change=='grid':specification['final_frequencies_hz']=specification['optimization_frequencies_hz']
    elif change=='provenance':specification['reported_point_provenance_required']=False
    elif change=='gain':specification['targets']['gain_min_dB']=8.
    else:specification['created_at']='2026-09-26T20:11:10'
    for consumer in (validate_specification,coupling60._specification,lambda s:study60.readiness(scene(),s)):
        with pytest.raises(ValueError):consumer(deepcopy(specification))


def test_pending_admission_and_execution_annotations_do_not_change_frozen_targets():
    specification=frozen_specification(created_at='2026-09-26T20:11:10Z')
    specification['execution']={'status':'running'}
    assert validate_specification(specification) is specification
    result=study60.readiness(scene(),specification)
    assert not result['ready'] and any('stability' in item for item in result['blockers'])
