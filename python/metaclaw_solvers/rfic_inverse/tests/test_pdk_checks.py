from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_inverse.geometry import resolve_seed,compile_candidate
from metaclaw_solvers.rfic_inverse.pdk_checks import connectivity_intent


def test_lvs_uses_documented_global_emitter_axes_without_changing_compact_model():
    seed=resolve_seed();before=deepcopy(seed['partition']['devices'])
    text,proof=connectivity_intent(seed)
    assert 'Nx=10 we=900n le=70n' in text
    assert proof['transistor_source_emitter_um']==[.07,.90]
    assert proof['rotation_deg']==270
    assert not proof['native_simulation_admitted']
    assert not proof['parameter_values_fitted_to_extraction']
    assert seed['partition']['devices']==before
    assert seed['partition']['devices'][0]['terminals']==['C','B','E','BN']
    assert 'RSUB_TAP VSS VSS ptap1' in text
    assert 'CCQ1 MATCH_BIAS RF_IN VSS rfcmim' in text
    assert proof['reference_label_mapping']=={'0':'VSS'}
    assert connectivity_intent(compile_candidate({'base_width_um':.62}))[0]==text


def test_unqualified_transistor_transform_is_not_silently_normalized():
    seed=resolve_seed()
    for c in seed['layout']['cells']:
        for r in c.get('references',[]):
            if r['cell_id'].startswith('npn13G2'):r['magnification']=2
    with pytest.raises(ValueError,match='transform'):connectivity_intent(seed)
