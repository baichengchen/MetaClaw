from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse.technology60 import (
    model_limits, technology_manifest, validate_operating_point,
)


def point():
    return dict(vbe_V=.85,vce_V=1.2,collector_current_A=.015,temperature_C=27.)


def test_stricter_maximum_voltage_overrides_measured_output_range():
    assert model_limits()["forward_output_measured_vce_V"] == [.4,2.]
    with pytest.raises(ValueError,match="vce"):
        validate_operating_point({**point(),"vce_V":1.61})
    assert validate_operating_point(point())["vce_V"]==1.2


@pytest.mark.parametrize("change",[{"vbe_V":.99},{"collector_current_A":.030},{"collector_current_A":0.},
                                    {"temperature_C":126.},{"vbe_V":True},{"vce_V":float("nan")}])
def test_actual_terminal_limits_are_enforced(change):
    with pytest.raises(ValueError):validate_operating_point({**point(),**change})


def test_stripe_current_limit_and_geometry_are_fixed():
    with pytest.raises(ValueError):validate_operating_point(point(),nx=1)
    with pytest.raises(ValueError):validate_operating_point(point(),nx=True)
    assert model_limits()["mask_emitter_width_um"]==.07
    assert model_limits()["mask_emitter_length_um"]==.90


def test_measurements_are_not_silently_promoted_to_broadband_qualification():
    manifest=technology_manifest()
    assert manifest["device"]["measured_frequency_coverage_Hz"]==[1e8,65e9]
    assert manifest["device"]["stability_investigation_Hz"]==[1e8,100e9]
    assert manifest["qualification"]=={
        "physical_partition":False,"loss_laws":False,
        "reason":"Source facts do not qualify compact de-embedding, shared bulk, or broadband material losses"}
    assert manifest["source_review"] is None
    assert len(manifest["unresolved"])==4

