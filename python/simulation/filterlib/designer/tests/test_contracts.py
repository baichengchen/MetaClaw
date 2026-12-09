"""Round-trip and validation checks for the designer contracts."""
import json

import pytest

from simulation.filterlib.designer.contracts import (
    ContractError, Evaluation, FilterPhysicalDesign, FilterRequirement, Layer, Polygon, Port,
    StopbandRequirement, Substrate)


def _requirement():
    return FilterRequirement(filter_class="bandpass", passband_low_hz=5.7e9, passband_high_hz=5.9e9,
                             stopbands=(StopbandRequirement(5.3e9, 5.4e9, 30.0),),
                             substrate=Substrate("ro4350b", 3.66, 0.0037, 0.762e-3)).validate()


def test_requirement_json_round_trip():
    r = _requirement()
    assert FilterRequirement.from_dict(json.loads(json.dumps(r.to_dict()))) == r


@pytest.mark.parametrize("kwargs", [dict(filter_class="bandpass", passband_low_hz=6e9, passband_high_hz=5e9),
                                    dict(filter_class="lowpass"), dict(filter_class="notch")])
def test_requirement_rejects_invalid(kwargs):
    with pytest.raises(ContractError):
        FilterRequirement(**kwargs).validate()


def _design():
    return FilterPhysicalDesign(
        topology="stepped_impedance_lowpass", parameters={"w_m": 1e-3}, parameter_bounds={"w_m": (1e-4, 2e-3)},
        board_outline=((0.0, 0.0), (0.02, 0.0), (0.02, 0.01), (0.0, 0.01)),
        stackup=(Layer("dielectric", 0.0, 0.762e-3, 3.66, 0.0037),),
        conductors=(Polygon("c0", "signal", ((0.0, 0.0045), (0.02, 0.0045), (0.02, 0.0055), (0.0, 0.0055))),),
        ports=(Port("P1", 50.0, (0.0, 0.005), (1.0, 0.0), 1e-3), Port("P2", 50.0, (0.02, 0.005), (-1.0, 0.0), 1e-3)),
        copper_thickness_m=35e-6, conductivity_s_per_m=5.8e7, substrate_id="ro4350b").finalize()


def test_physical_design_revision_binds_content():
    d = _design()
    data = json.loads(json.dumps(d.to_dict()))
    assert FilterPhysicalDesign.from_dict(data) == d
    data["parameters"]["w_m"] = 2e-3
    with pytest.raises(ContractError):
        FilterPhysicalDesign.from_dict(data)


def test_revision_survives_integer_valued_float_transport():
    # A browser YAML codec writes 0.0 or 50.0 as 0 / 50; identity must not change.
    d = _design()
    data = json.loads(json.dumps(d.to_dict()))
    data["board_outline"] = [[int(x) if float(x).is_integer() else x for x in pt] for pt in data["board_outline"]]
    data["ports"][0]["z0_ohm"] = 50
    assert FilterPhysicalDesign.from_dict(data).revision == d.revision


def test_converged_badge_requires_qualification():
    with pytest.raises(ContractError):
        Evaluation(engine="harp_v1", engine_version="x", fidelity="full_wave_harp", design_revision="r",
                   status="completed", badge="em_converged").validate()
    with pytest.raises(ContractError):
        Evaluation(engine="circuit", engine_version="x", fidelity="circuit", design_revision="r",
                   status="completed", badge="em_converged").validate()
