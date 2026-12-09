"""Shared harmonic power arithmetic; no native execution or convergence claim."""
from copy import deepcopy
import pytest
from metaclaw_core.antenna_power_response import from_harmonic, validate


def harmonic():
    return dict(schema='metaclaw.hfss-antenna-power/1',frequencies_hz=[60e9],
        phasor='exp(+jwt)',amplitude_convention='peak',
        incident_power_w=[2.],accepted_power_w=[1.8],radiated_power_w=[1.6],
        copper_loss_w=[.1],dielectric_loss_w=[.1],
        prad_over_pinc=[.8],pcu_over_pinc=[.05],pdiel_over_pinc=[.05])


def test_watts_preserved_and_normalized_separately():
    original=harmonic(); before=deepcopy(original)
    result=from_harmonic(original,[60e9])
    assert original == before
    assert result['raw_units']=='W' and result['raw_transform']=='native_harmonic_phasor'
    assert result['raw_spectral']['radiated']==[1.6]
    assert result['normalized_power_w']['radiated']==[.8]
    assert result['normalized_power_w']['incident']==[1.]
    assert result['convergence_qualified'] is False


@pytest.mark.parametrize('fault',['missing','truncated','zero','nan','bool','ratio','scope',
    'missing_phasor','wrong_phasor','missing_amplitude','rms'])
def test_invalid_native_integrals_reject_without_balance_repair(fault):
    value=harmonic()
    if fault=='missing':value.pop('copper_loss_w')
    elif fault=='truncated':value['copper_loss_w']=[]
    elif fault=='zero':value['incident_power_w']=[0.]
    elif fault=='nan':value['dielectric_loss_w']=[float('nan')]
    elif fault=='bool':value['radiated_power_w']=[True]
    elif fault=='ratio':value['pcu_over_pinc']=[.9]
    elif fault=='scope':value['frequencies_hz']=[59e9]
    elif fault=='missing_phasor':value.pop('phasor')
    elif fault=='wrong_phasor':value['phasor']='exp(-jwt)'
    elif fault=='missing_amplitude':value.pop('amplitude_convention')
    elif fault=='rms':value['amplitude_convention']='rms'
    with pytest.raises((KeyError,ValueError)):from_harmonic(value,[60e9])


def test_transport_does_not_clip_signed_diagnostic_integral():
    value=harmonic();value['radiated_power_w']=[-.2];value['prad_over_pinc']=[-.1]
    result=from_harmonic(value,[60e9])
    assert result['raw_spectral']['radiated']==[-.2]
    assert result['normalized_power_w']['radiated']==[-.1]


@pytest.mark.parametrize('claim',[None,True,'false',0])
def test_transport_cannot_claim_convergence(claim):
    result=from_harmonic(harmonic(),[60e9]);result['convergence_qualified']=claim
    with pytest.raises(ValueError,match='qualification'):validate(result,[60e9])
