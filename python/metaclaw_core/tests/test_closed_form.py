"""Physical limits, conservation and actual HTTP/CLI contracts, without solvers."""

import copy
import http.client
import math
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from metaclaw_core.closed_form import InputError, describe, describe_catalog, evaluate, list_evaluators
from metaclaw_core.closed_form.api import C0, EPS0, ETA0, MU0
from metaclaw_core.closed_form.http import MAX_BODY_BYTES, PREFIX, make_server
from metaclaw_core.yaml_io import dumps, loads


def output(key, **inputs):
    return evaluate(key, inputs)["outputs"]


def test_coulomb_gradient_gauss_flux_and_zero_charge():
    q, r, dr = -3e-9, 0.2, 1e-6
    p = dict(charge_c=q, distance_m=r, epsilon_r=4)
    result = evaluate("coulomb_point", p)
    assert result["exactness_class"] == "R"
    assert "elementary" in result["model"]
    vminus = output("coulomb_point", **{**p, "distance_m": r - dr})["potential_v"]
    vplus = output("coulomb_point", **{**p, "distance_m": r + dr})["potential_v"]
    assert result["outputs"]["field_radial_v_m"] == pytest.approx(-(vplus - vminus) / (2 * dr), rel=1e-9)
    assert result["checks"]["enclosed_charge_from_gauss_c"] == pytest.approx(q, rel=1e-14)
    assert output("coulomb_point", charge_c=0, distance_m=r)["field_radial_v_m"] == 0


@pytest.mark.parametrize("first,second", [(ETA0, ETA0), (ETA0, ETA0 / 1.5), (1, 1e6), (100, 20)])
def test_fresnel_boundary_continuity_and_energy(first, second):
    result = output("fresnel_normal", eta1_ohm=first, eta2_ohm=second)
    r, t = result["electric_reflection"], result["electric_transmission"]
    assert 1 + r == pytest.approx(t, abs=1e-14)
    assert (1 - r) / first == pytest.approx(t / second, abs=1e-14)
    assert r*r + first / second * t*t == pytest.approx(1, abs=1e-14)
    if first == second:
        assert r == 0 and t == 1


def test_coax_capacitance_from_field_energy_and_scaling():
    inner, outer, er = 0.001, 0.003, 2.1
    result = output("coax_tem", inner_radius_m=inner, outer_radius_m=outer, epsilon_r=er)
    count = 4000
    dr = (outer - inner) / count
    # Independently integrate the stored radial electrostatic energy for 1 V.
    energy = sum(0.5 * EPS0 * er * (1 / ((inner + (i + .5)*dr) * math.log(outer/inner)))**2
                 * 2*math.pi * (inner + (i + .5)*dr) * dr for i in range(count))
    assert 2 * energy == pytest.approx(result["capacitance_f_m"], rel=2e-8)
    assert result["inductance_h_m"] * result["capacitance_f_m"] == pytest.approx(MU0 * EPS0 * er)
    scaled = output("coax_tem", inner_radius_m=10*inner, outer_radius_m=10*outer, epsilon_r=er)
    assert scaled["impedance_ohm"] == pytest.approx(result["impedance_ohm"])


GUIDE = dict(width_m=.02286, height_m=.01016, frequency_hz=1e10, mode="TE", m=1, n=0)


def test_waveguide_cutoff_and_group_velocity_from_dispersion_derivative():
    result = output("rectangular_waveguide", **GUIDE)
    assert result["cutoff_hz"] == pytest.approx(6.557140376202975e9)
    df = 1000
    lower = output("rectangular_waveguide", **{**GUIDE, "frequency_hz": GUIDE["frequency_hz"] - df})
    upper = output("rectangular_waveguide", **{**GUIDE, "frequency_hz": GUIDE["frequency_hz"] + df})
    numerical_velocity = 4 * math.pi * df / (upper["beta_rad_m"] - lower["beta_rad_m"])
    assert result["group_velocity_m_s"] == pytest.approx(numerical_velocity, rel=1e-8)
    assert result["wave_impedance_ohm"]["real"] > ETA0
    cutoff = output("rectangular_waveguide", **{**GUIDE, "frequency_hz": result["cutoff_hz"]})
    assert cutoff["state"] == "cutoff" and cutoff["wave_impedance_ohm"] is None
    assert cutoff["group_velocity_m_s"] is None


@pytest.mark.parametrize("mode,m,n,sign", [("TE", 1, 0, 1), ("TM", 1, 1, -1)])
def test_evanescent_guide_has_decaying_branch_and_correct_reactance(mode, m, n, sign):
    result = evaluate("rectangular_waveguide", {**GUIDE, "frequency_hz": 1e9, "mode": mode, "m": m, "n": n})
    values = result["outputs"]
    assert values["state"] == "evanescent"
    assert values["attenuation_np_m"] > 0 and values["beta_rad_m"] == 0
    assert values["wave_impedance_ohm"]["imag"] * sign > 0
    assert values["group_velocity_m_s"] is None
    assert abs(result["checks"]["dispersion_relative_residual"]) < 1e-14


def test_skin_depth_power_integral_and_frequency_limit():
    sigma, frequency = 5.8e7, 1e6
    result = output("skin_depth", frequency_hz=frequency, conductivity_s_m=sigma)
    delta, zs = result["skin_depth_m"], result["surface_impedance_ohm"]
    assert delta == pytest.approx(66.085493e-6, rel=1e-6)
    # For Hpeak(0)=1, integral sigma*|E(z)|^2/2 dz equals Re(Zs)/2.
    integrated_dissipation = sigma * (zs["real"]**2 + zs["imag"]**2) * delta / 4
    assert integrated_dissipation == pytest.approx(zs["real"] / 2)
    higher = output("skin_depth", frequency_hz=4*frequency, conductivity_s_m=sigma)
    assert higher["skin_depth_m"] == pytest.approx(delta / 2)


def test_dipole_integrated_far_field_and_current_normalization():
    frequency, length, current = 1e8, .01, 2
    result = output("hertzian_dipole", frequency_hz=frequency, length_m=length, current_peak_a=current)
    k, steps = 2*math.pi*frequency/C0, 4000
    dt = math.pi / steps
    integrated_power = sum(ETA0*(k*current*length)**2/(32*math.pi**2)
                           * math.sin((i+.5)*dt)**3 * 2*math.pi*dt for i in range(steps))
    assert result["radiated_power_w"] == pytest.approx(integrated_power, rel=1e-10)
    assert result["radiated_power_w"] == pytest.approx(current**2*result["radiation_resistance_ohm"]/2)
    assert result["directivity"] == 1.5
    zero = output("hertzian_dipole", frequency_hz=frequency, length_m=length, current_peak_a=0)
    assert zero["radiated_power_w"] == 0


def test_rayleigh_small_size_agrees_with_exact_mie_dipole_coefficient():
    radius, x, refractive_index = 1e-3, .03, 1.5
    frequency = C0*x/(2*math.pi*radius)
    result = output("rayleigh_sphere", frequency_hz=frequency, radius_m=radius, sphere_epsilon_r=refractive_index**2)

    def riccati(z):
        psi = math.sin(z)/z - math.cos(z)
        derivative = math.sin(z) - psi/z
        chi = -math.cos(z)/z - math.sin(z)
        chi_derivative = -math.cos(z) - chi/z
        return psi, derivative, complex(psi, -chi), complex(derivative, -chi_derivative)

    psi, dp, xi, dx = riccati(x)
    internal, di, _, _ = riccati(refractive_index*x)
    a1 = (refractive_index*internal*dp - psi*di)/(refractive_index*internal*dx - xi*di)
    b1 = (internal*dp - refractive_index*psi*di)/(internal*dx - refractive_index*xi*di)
    exact_dipole_cross_section = 6*math.pi*(abs(a1)**2+abs(b1)**2)/(x/radius)**2
    assert result["scattering_cross_section_m2"] == pytest.approx(exact_dipole_cross_section, rel=1e-3)
    doubled_frequency = output("rayleigh_sphere", frequency_hz=2*frequency, radius_m=radius, sphere_epsilon_r=refractive_index**2)
    assert doubled_frequency["scattering_cross_section_m2"] == pytest.approx(16*result["scattering_cross_section_m2"])
    assert output("rayleigh_sphere", frequency_hz=frequency, radius_m=radius, sphere_epsilon_r=1)["scattering_cross_section_m2"] == 0


@pytest.mark.parametrize("bad", [True, False, "1", None, float("nan"), float("inf"), -float("inf"), {}, [], 10**400])
def test_strict_types_and_finite_input(bad):
    with pytest.raises(InputError):
        evaluate("coulomb_point", {"charge_c": 1e-9, "distance_m": bad})


@pytest.mark.parametrize("key,inputs", [
    ("coulomb_point", {"charge_c": 1, "distance_m": 0}),
    ("coulomb_point", {"charge_c": 1}),
    ("coulomb_point", {"charge_c": 1, "distance_m": 1, "expression": "1+1"}),
    ("coulomb_point", {1: 1}),
    ("coax_tem", {"inner_radius_m": 1, "outer_radius_m": 1}),
    ("rectangular_waveguide", {**GUIDE, "m": 0}),
    ("rectangular_waveguide", {**GUIDE, "mode": "TM"}),
    ("rectangular_waveguide", {**GUIDE, "m": 1.0}),
    ("skin_depth", {"frequency_hz": 1e9, "conductivity_s_m": 1e-3}),
    ("hertzian_dipole", {"frequency_hz": 1e9, "current_peak_a": 1, "length_m": 1}),
    ("rayleigh_sphere", {"frequency_hz": 1e9, "radius_m": .003, "sphere_epsilon_r": 100}),
    ("unknown", {}),
])
def test_invalid_geometry_and_reduction_domains_fail_closed(key, inputs):
    with pytest.raises(InputError):
        evaluate(key, inputs)


def test_discovery_examples_are_executable_and_inputs_are_not_mutated():
    assert len(list_evaluators()) == 7
    for item in list_evaluators():
        detail = describe(item["id"])
        p = detail["example_request"]["inputs"]
        before = copy.deepcopy(p)
        result = evaluate(item["id"], p)
        assert p == before
        assert loads(dumps(result)) == result
        assert detail["proof_outline"] and detail["extensions"] and detail["references"]
        p.clear()
        assert describe(item["id"])["example_request"]["inputs"]


def test_published_schema_source_matches_executable_api():
    repository = Path(__file__).resolve().parents[3]
    source = repository / "demos/metaRayBan_antenna/site/lib/closed-form/evaluators.yaml"
    assert loads(source.read_text(encoding="utf-8")) == describe_catalog()


@pytest.fixture
def http_service():
    server = make_server(0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield server
    finally:
        server.shutdown()
        worker.join(timeout=5)
        server.server_close()


def request(server, method, route, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.request(method, route, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), loads(response.read().decode("utf-8"))
    finally:
        connection.close()


def test_actual_http_discovery_evaluation_and_cors(http_service):
    status, headers, payload = request(http_service, "GET", PREFIX + "/evaluators.yaml")
    assert status == 200 and len(payload["evaluators"]) == 7
    assert headers["Content-Type"].startswith("application/yaml")
    status, _, detail = request(http_service, "GET", PREFIX + "/evaluators/fresnel_normal.yaml")
    assert status == 200
    status, headers, result = request(http_service, "POST", PREFIX + "/evaluate", dumps(detail["example_request"]),
                                      {"Content-Type": "application/yaml", "Origin": "https://metahz.ai"})
    assert status == 200
    assert result["outputs"]["power_reflectance"] == pytest.approx(.04)
    assert headers["Access-Control-Allow-Origin"] == "https://metahz.ai"
    assert "Access-Control-Allow-Credentials" not in headers


@pytest.mark.parametrize("method,route,body,headers,expected", [
    ("GET", PREFIX + "/evaluators.yaml", None, {"Host": "evil.example"}, 403),
    ("GET", PREFIX + "/evaluators.yaml", None, {"Origin": "https://evil.example"}, 403),
    ("GET", PREFIX + "/evaluators.yaml?file=anything", None, {}, 400),
    ("GET", PREFIX + "/evaluators/../../README.yaml", None, {}, 404),
    ("POST", PREFIX + "/evaluate", "{}", {"Content-Type": "application/json"}, 415),
    ("POST", PREFIX + "/evaluate", "a: 1\na: 2", {"Content-Type": "application/yaml"}, 400),
    ("POST", PREFIX + "/evaluate", "evaluator: unknown\ninputs: {}", {"Content-Type": "application/yaml"}, 422),
    ("POST", PREFIX + "/evaluate", "x"*(MAX_BODY_BYTES+1), {"Content-Type": "application/yaml"}, 413),
    ("POST", PREFIX + "/evaluate", "{}", {"Content-Type": "application/yaml", "Transfer-Encoding": "chunked"}, 411),
])
def test_http_rejects_unsupported_and_unsafe_requests(http_service, method, route, body, headers, expected):
    status, _, payload = request(http_service, method, route, body, headers)
    assert status == expected and payload["error"]


def test_cli_real_process_uses_source_package_and_yaml_stdin():
    result = subprocess.run([sys.executable, "-m", "metaclaw_core.closed_form", "evaluate", "coulomb_point", "--input", "-"],
                            input="charge_c: 1e-9\ndistance_m: 0.1\n", capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[2], timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    assert loads(result.stdout)["outputs"]["potential_v"] == pytest.approx(89.87551786, rel=1e-8)
