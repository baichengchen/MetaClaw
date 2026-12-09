"""Tests for the natural-language intent parser."""
import json
import pytest

from simulation.filterlib.designer.contracts import FilterRequirement
from simulation.filterlib.designer.intent import interpret


def test_handover_prompt_1_wifi_bandpass():
    prompt = (
        "Build a 5.8 GHz Wi-Fi bandpass on 0.8 mm RO4350B, 200 MHz BW, "
        "S11 < −15 dB, rejection 30 dB at 5.4 and 6.2 GHz."
    )
    res = interpret(prompt)
    assert not res["errors"], f"Unexpected errors: {res['errors']}"
    req = res["requirement"]
    assert req is not None
    assert req.filter_class == "bandpass"
    assert req.passband_low_hz == pytest.approx(5.7e9)
    assert req.passband_high_hz == pytest.approx(5.9e9)
    assert req.min_return_loss_db == pytest.approx(15.0)

    # Substrate: RO4350B with user-stated 0.8 mm non-catalog height
    assert req.substrate is not None
    assert req.substrate.id == "ro4350b"
    assert req.substrate.height_m == pytest.approx(0.8e-3)
    assert any("non-catalog height" in a["reason"] for a in res["assumptions"])

    # Stopbands: two point bands at 5.4 and 6.2 GHz with 30 dB rejection
    assert len(req.stopbands) == 2
    assert all(sb.min_attenuation_db == pytest.approx(30.0) for sb in req.stopbands)
    assert req.stopbands[0].f_low_hz == pytest.approx(5.4e9)
    assert req.stopbands[0].f_high_hz == pytest.approx(5.4e9)
    assert req.stopbands[1].f_low_hz == pytest.approx(6.2e9)
    assert req.stopbands[1].f_high_hz == pytest.approx(6.2e9)

    # Check serialization round-trip
    data = json.loads(json.dumps(req.to_dict()))
    assert FilterRequirement.from_dict(data) == req


def test_handover_prompt_2_lpf_harmonics_fr4():
    prompt = "A compact 2.45 GHz LPF that kills the second and third harmonics, on FR-4."
    res = interpret(prompt)
    assert not res["errors"], f"Unexpected errors: {res['errors']}"
    req = res["requirement"]
    assert req is not None
    assert req.filter_class == "lowpass"
    assert req.passband_low_hz is None
    # Cutoff chosen between f and 2f (1.25 * 2.45 GHz = 3.0625 GHz)
    assert req.passband_high_hz == pytest.approx(1.25 * 2.45e9)
    assert any("requires a cutoff between f and 2f" in a["reason"] for a in res["assumptions"])

    # Substrate: FR-4 with default height
    assert req.substrate is not None
    assert req.substrate.id == "fr4"
    assert req.substrate.height_m == pytest.approx(1.6e-3)

    # Stopbands: point stopbands at 2nd (4.9 GHz) and 3rd (7.35 GHz) harmonics
    assert len(req.stopbands) == 2
    assert req.stopbands[0].f_low_hz == pytest.approx(4.9e9)
    assert req.stopbands[0].f_high_hz == pytest.approx(4.9e9)
    assert req.stopbands[1].f_low_hz == pytest.approx(7.35e9)
    assert req.stopbands[1].f_high_hz == pytest.approx(7.35e9)

    # Ambiguities: "compact" has no numeric bounds, FR-4 has dispersion warning
    assert any("compact" in amb["message"].lower() for amb in res["ambiguities"])
    assert any("dispersion" in amb["message"].lower() for amb in res["ambiguities"])

    # Round-trip
    data = json.loads(json.dumps(req.to_dict()))
    assert FilterRequirement.from_dict(data) == req


def test_handover_prompt_3_rfic_60ghz_notch_fails_closed():
    prompt = "Put a sharp 60 GHz notch into my RFIC feed line."
    res = interpret(prompt)
    assert res["requirement"] is None
    # Both RFIC and 60 GHz should be flagged
    error_msgs = [e["message"] for e in res["errors"]]
    assert any("RFIC" in msg for msg in error_msgs)
    assert any("60 GHz" in msg or "40 GHz" in msg for msg in error_msgs)


def test_handover_prompt_4_group_delay_flat_fails_closed_without_band():
    prompt = "Find any copper shape giving group delay flat within 0.1 ns."
    res = interpret(prompt)
    assert res["requirement"] is None
    # Group delay extracted
    assert any("100 ps" in expl or "0.1 ns" in expl for expl in res["explanation"])
    # Ambiguity / error indicates missing filter class or passband
    error_fields = [e["field"] for e in res["errors"]]
    assert "filter_class" in error_fields or "passband" in error_fields


def test_explicit_passband_range():
    prompt = "2.40-2.4835 GHz bandpass filter on RO4003C with 0.5 dB ripple, 75 ohm system"
    res = interpret(prompt)
    assert not res["errors"]
    req = res["requirement"]
    assert req is not None
    assert req.filter_class == "bandpass"
    assert req.passband_low_hz == pytest.approx(2.40e9)
    assert req.passband_high_hz == pytest.approx(2.4835e9)
    assert req.ripple_db == pytest.approx(0.5)
    assert req.port_z0_ohm == pytest.approx(75.0)
    assert req.substrate is not None and req.substrate.id == "ro4003c"


def test_contradiction_stopband_inside_passband():
    prompt = "5.8 GHz bandpass filter, 200 MHz BW, rejection 30 dB at 5.8 GHz on RO4350B"
    res = interpret(prompt)
    assert res["requirement"] is None
    assert any("overlaps with passband" in e["message"] for e in res["errors"])


def test_contradiction_negative_bandwidth():
    prompt = "Bandpass filter from 5.9 to 5.7 GHz on RO4350B"
    res = interpret(prompt)
    assert res["requirement"] is None
    assert any("Contradiction in passband edges" in e["message"] for e in res["errors"])


def test_unsupported_technologies():
    for tech in ["waveguide cavity filter at 10 GHz", "active op-amp lowpass at 1 kHz", "SAW filter at 900 MHz"]:
        res = interpret(tech)
        assert res["requirement"] is None
        assert any(e["field"] == "technology" for e in res["errors"])


def test_unknown_substrate():
    prompt = "5.8 GHz bandpass filter, 200 MHz BW on Arlon25N"
    res = interpret(prompt)
    # Substrate is not recognized -> flagged in ambiguities as error
    assert any("not recognized" in a["message"] for a in res["ambiguities"])


def test_numeric_size_constraint():
    prompt = "5.8 GHz bandpass, 200 MHz BW on RO4350B under 20x10 mm"
    res = interpret(prompt)
    assert not res["errors"]
    req = res["requirement"]
    assert req is not None
    assert req.max_area_m2 == pytest.approx(200.0e-6)
    assert req.max_length_m == pytest.approx(0.02)


def test_user_overrides():
    prompt = "5.8 GHz Wi-Fi bandpass on RO4350B, 200 MHz BW"
    overrides = {
        "order": 5,
        "ripple_db": 0.2,
        "port_z0_ohm": 75.0,
        "topology": "hairpin_bandpass",
    }
    res = interpret(prompt, overrides=overrides)
    assert not res["errors"]
    req = res["requirement"]
    assert req is not None
    assert req.order == 5
    assert req.ripple_db == pytest.approx(0.2)
    assert req.port_z0_ohm == pytest.approx(75.0)
    assert req.topology == "hairpin_bandpass"
    # Assumptions must record user overrides
    user_assumptions = [a for a in res["assumptions"] if a["source"] == "user"]
    assert len(user_assumptions) >= 4


def test_coordinator_defect_1_point_rejection():
    prompt = "5.8 GHz bandpass, 200 MHz BW, rejection 30 dB at 5.4 and 6.2 GHz on RO4350B"
    res = interpret(prompt)
    assert not res["errors"]
    req = res["requirement"]
    assert req is not None
    assert len(req.stopbands) == 2
    # Verify point stopband: f_low_hz == f_high_hz == stated frequency
    assert req.stopbands[0].f_low_hz == pytest.approx(5.4e9)
    assert req.stopbands[0].f_high_hz == pytest.approx(5.4e9)
    assert req.stopbands[1].f_low_hz == pytest.approx(6.2e9)
    assert req.stopbands[1].f_high_hz == pytest.approx(6.2e9)


def test_coordinator_defect_2_headline_prompt_no_class_word():
    prompt = "5.8 GHz, 200 MHz bandwidth, 0.5 dB ripple, S11 below -15 dB and small PCB"
    res = interpret(prompt)
    assert not res["errors"]
    req = res["requirement"]
    assert req is not None
    assert req.filter_class == "bandpass"
    assert req.passband_low_hz == pytest.approx(5.7e9)
    assert req.passband_high_hz == pytest.approx(5.9e9)
    assert req.ripple_db == pytest.approx(0.5)
    assert req.min_return_loss_db == pytest.approx(15.0)
    # Recorded as an explicit assumption
    assert any("interpreted as bandpass" in a["reason"] for a in res["assumptions"])


def test_coordinator_defect_3_bandstop_wide_rejection_substrate():
    prompt = "2.4 GHz bandstop notch, 100 MHz wide, 25 dB rejection, RO4350B 0.762 mm"
    res = interpret(prompt)
    assert not res["errors"], f"Unexpected errors: {res['errors']}"
    req = res["requirement"]
    assert req is not None
    assert req.filter_class == "bandstop"
    # passband_low_hz and passband_high_hz are the edges of the rejected band
    assert req.passband_low_hz == pytest.approx(2.35e9)
    assert req.passband_high_hz == pytest.approx(2.45e9)
    # Stated rejection becomes a point stopband at the center frequency
    assert len(req.stopbands) == 1
    assert req.stopbands[0].f_low_hz == pytest.approx(2.4e9)
    assert req.stopbands[0].f_high_hz == pytest.approx(2.4e9)
    assert req.stopbands[0].min_attenuation_db == pytest.approx(25.0)
    # Substrate thickness after name
    assert req.substrate is not None
    assert req.substrate.id == "ro4350b"
    assert req.substrate.height_m == pytest.approx(0.762e-3)


def test_coordinator_defect_4_bandwidth_phrasings():
    phrasings = [
        "100 MHz wide",
        "100 MHz BW",
        "bandwidth of 100 MHz",
        "3 dB bandwidth 100 MHz",
        "bandwidth: 100 MHz",
    ]
    for phr in phrasings:
        prompt = f"5.8 GHz bandpass, {phr} on RO4350B"
        res = interpret(prompt)
        assert not res["errors"], f"Failed for phrasing {phr}: {res['errors']}"
        req = res["requirement"]
        assert req is not None
        assert req.passband_low_hz == pytest.approx(5.75e9)
        assert req.passband_high_hz == pytest.approx(5.85e9)


def test_coordinator_defect_5_hairpin_prompt_and_implied_class():
    prompt = "hairpin filter 2.4 to 2.5 GHz, 5th order Chebyshev, 0.762 mm RO4350B, 25 dB at 2.2 GHz"
    res = interpret(prompt)
    assert not res["errors"], f"Unexpected errors: {res['errors']}"
    req = res["requirement"]
    assert req is not None
    assert req.filter_class == "bandpass"
    assert req.passband_low_hz == pytest.approx(2.4e9)
    assert req.passband_high_hz == pytest.approx(2.5e9)
    assert req.topology == "hairpin_bandpass"
    assert req.order == 5
    assert req.prototype == "chebyshev"
    assert req.substrate is not None
    assert req.substrate.id == "ro4350b"
    assert req.substrate.height_m == pytest.approx(0.762e-3)

    # Point stopband at 2.2 GHz with 25 dB rejection
    assert len(req.stopbands) == 1
    assert req.stopbands[0].f_low_hz == pytest.approx(2.2e9)
    assert req.stopbands[0].f_high_hz == pytest.approx(2.2e9)
    assert req.stopbands[0].min_attenuation_db == pytest.approx(25.0)

    # Inferred class assumption
    assert any("inferred from topology hint 'hairpin'" in a["reason"] for a in res["assumptions"])


def test_coordinator_defect_5_topology_class_conflicts():
    for bad_prompt in [
        "stepped-impedance bandpass filter from 2 to 3 GHz",
        "hairpin lowpass filter with cutoff 2.5 GHz",
        "open-stub bandstop highpass filter above 5 GHz",
    ]:
        res = interpret(bad_prompt)
        assert res["requirement"] is None
        assert any(e["field"] == "topology" and "conflicts" in e["message"] for e in res["errors"])


def test_coordinator_defect_5_topologies_imply_classes():
    cases = [
        ("parallel-coupled filter from 5.7 to 5.9 GHz on RO4350B", "bandpass", "parallel_coupled_bandpass"),
        ("coupled-line filter from 5.7 to 5.9 GHz on RO4350B", "bandpass", "parallel_coupled_bandpass"),
        ("interdigital filter from 5.7 to 5.9 GHz on RO4350B", "bandpass", "parallel_coupled_bandpass"),
        ("combline filter from 5.7 to 5.9 GHz on RO4350B", "bandpass", "hairpin_bandpass"),
        ("stepped-impedance filter with cutoff 2.5 GHz on RO4350B", "lowpass", "stepped_impedance_lowpass"),
        ("stub notch filter at 5.8 GHz, 200 MHz BW on RO4350B", "bandstop", "stub_bandstop"),
        ("open-stub bandstop filter at 5.8 GHz, 200 MHz BW on RO4350B", "bandstop", "stub_bandstop"),
    ]
    for prompt, expected_class, expected_topo in cases:
        res = interpret(prompt)
        assert not res["errors"], f"Errors for {prompt}: {res['errors']}"
        req = res["requirement"]
        assert req is not None, f"No requirement for {prompt}"
        assert req.filter_class == expected_class
        assert req.topology == expected_topo
        assert any("inferred from topology hint" in a["reason"] for a in res["assumptions"])


def test_coordinator_defect_6_explicit_cutoff_not_moved_lpf():
    cases = [
        ("stepped impedance filter 3 GHz cutoff on RO4003C 0.508mm", 3.0e9),
        ("lowpass filter with 2.5 GHz corner on FR-4", 2.5e9),
        ("LPF with -3 dB frequency 1.8 GHz on RO4350B", 1.8e9),
        ("LPF with passband up to 2 GHz on RO4350B", 2.0e9),
        ("stepped-impedance filter with cutoff 2.5 GHz on RO4350B", 2.5e9),
    ]
    for prompt, expected_cutoff in cases:
        res = interpret(prompt)
        assert not res["errors"], f"Errors for {prompt}: {res['errors']}"
        req = res["requirement"]
        assert req is not None
        assert req.filter_class == "lowpass"
        assert req.passband_high_hz == pytest.approx(expected_cutoff)
        # Must have NO assumption record moving or scaling the cutoff
        assert not any(a["field"] == "passband_high_hz" for a in res["assumptions"])


def test_coordinator_defect_6_explicit_cutoff_not_moved_hpf():
    cases = [
        ("highpass filter 5 GHz cutoff on RO4350B", 5.0e9),
        ("HPF with corner 4 GHz on RO4003C", 4.0e9),
        ("HPF with passband above 6 GHz on RO4350B", 6.0e9),
    ]
    for prompt, expected_cutoff in cases:
        res = interpret(prompt)
        assert not res["errors"], f"Errors for {prompt}: {res['errors']}"
        req = res["requirement"]
        assert req is not None
        assert req.filter_class == "highpass"
        assert req.passband_low_hz == pytest.approx(expected_cutoff)
        # Must have NO assumption record moving or scaling the cutoff
        assert not any(a["field"] == "passband_low_hz" for a in res["assumptions"])


def test_coordinator_defect_6_operating_freq_still_uses_rule():
    # When phrased by an operating frequency without cutoff/corner phrasing:
    res_lpf = interpret("2.45 GHz lowpass filter on FR-4")
    assert not res_lpf["errors"]
    req_lpf = res_lpf["requirement"]
    assert req_lpf is not None
    assert req_lpf.passband_high_hz == pytest.approx(1.25 * 2.45e9)
    assert any(a["field"] == "passband_high_hz" and "1.25*f0" in a["reason"] for a in res_lpf["assumptions"])

    res_hpf = interpret("5 GHz highpass filter on RO4350B")
    assert not res_hpf["errors"]
    req_hpf = res_hpf["requirement"]
    assert req_hpf is not None
    assert req_hpf.passband_low_hz == pytest.approx(0.8 * 5.0e9)
    assert any(a["field"] == "passband_low_hz" and "0.8*f0" in a["reason"] for a in res_hpf["assumptions"])





def test_rejection_before_at_keeps_point_stopband():
    # "30 dB rejection at 4.8 GHz" once dropped the stopband silently and let the planner pick order 1.
    for prompt in ("2.4 GHz lowpass, 0.1 dB ripple Chebyshev, 50 ohm, FR4 1.6 mm, 30 dB rejection at 4.8 GHz",
                   "2.4 GHz lowpass, 0.1 dB ripple Chebyshev, 50 ohm, FR4 1.6 mm, rejection 30 dB at 4.8 GHz",
                   "2.4 GHz lowpass, 0.1 dB ripple Chebyshev, 50 ohm, FR4 1.6 mm, 30 dB attenuation at 4.8 GHz"):
        res = interpret(prompt)
        assert not res["errors"]
        req = res["requirement"]
        assert len(req.stopbands) == 1
        assert req.stopbands[0].f_low_hz == pytest.approx(4.8e9)
        assert req.stopbands[0].f_high_hz == pytest.approx(4.8e9)
        assert req.stopbands[0].min_attenuation_db == pytest.approx(30.0)
        # The stopband frequency is not mistaken for the cutoff
        assert req.passband_high_hz < 4.8e9


def test_rejection_without_frequency_warns_outside_bandstop():
    res = interpret("2.4 GHz lowpass, 50 ohm, FR4 1.6 mm, 30 dB rejection")
    assert not res["errors"]
    assert res["requirement"].stopbands == ()
    assert any(a["field"] == "stopbands" and a["severity"] == "warning" for a in res["ambiguities"])
