import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.objectives import amplifier_metrics,rank_key
from metaclaw_core.rfic_inverse_contract import validate_proposal,PROPOSAL_SCHEMA

SPEC=dict(gain_min_dB=10.,s11_max_dB=-10.,s22_max_dB=-10.,mu_min=1.05,mu_prime_min=1.05,
    dc_power_max_W=.04,normalization=dict(gain_dB=1.,reflection_dB=1.,mu=.05,DC_power_W=.005))


def test_gain_does_not_override_stability_or_matching():
    good=np.array([[[.1,.005],[4,.1]]],complex)
    bad=np.array([[[.9,.3],[10,.9]]],complex)
    a=amplifier_metrics([50_000_000_000],good,.03,SPEC)
    b=amplifier_metrics([50_000_000_000],bad,.03,SPEC)
    assert a['feasible'] and not b['feasible']
    assert b['minimum_gain_dB']>a['minimum_gain_dB']
    assert rank_key(dict(eligible=True,metrics=a))<rank_key(dict(eligible=True,metrics=b))
    with pytest.raises(ValueError):rank_key(dict(eligible=False,metrics=a))


def test_all_frequencies_both_reflections_and_all_dc_supplies_count():
    matrix=np.array([[[.1,.005],[4,.1]],[[.1,.005],[4,.5]]],complex)
    result=amplifier_metrics([48_000_000_000,52_000_000_000],matrix,.045,SPEC)
    assert not result['feasible']
    assert result['frequencies'][1]['violations']['s22']>0
    assert result['frequencies'][0]['violations']['dc']==pytest.approx(1.)


def test_degenerate_stability_is_not_a_pass_and_reflection_null_is_finite():
    result=amplifier_metrics([50_000_000_000],np.array([[[0,0],[4,0]]],complex),.03,SPEC)
    assert not result['stability_defined'] and not result['feasible']
    assert result['frequencies'][0]['s11_magnitude']==0
    assert np.isfinite(result['worst_s11_dB'])


def test_proposals_cannot_edit_metrics_or_break_geometry_grammar():
    space=[dict(id='input_width',object_id='actual_input_trace',kind='width',unit='um',minimum=.2,maximum=.4,step=.02,initial=.2)]
    proposal=dict(schema=PROPOSAL_SCHEMA,parent_candidate_id='candidate_a',hypothesis='Change physical input width',
        operations=[dict(parameter_id='input_width',value_um=.22)])
    args=dict(parent_id='candidate_a',search_space=space,current_parameters={'input_width':.2})
    assert validate_proposal(proposal,**args)=={'input_width':.22}
    for operation in ({'parameter_id':'gain','value_um':12},{'parameter_id':'input_width','value_um':.21},
                      {'parameter_id':'input_width','value_um':.2}):
        with pytest.raises(ValueError):validate_proposal({**proposal,'operations':[operation]},**args)
    with pytest.raises(ValueError):validate_proposal({**proposal,'parent_candidate_id':'stale'},**args)
    with pytest.raises(ValueError):validate_proposal({**proposal,'gain':20},**args)
