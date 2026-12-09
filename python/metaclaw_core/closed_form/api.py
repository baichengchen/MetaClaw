"""Source API for seven explicitly scoped electromagnetic closed forms.

All quantities are SI, harmonic amplitudes are peak, and the time convention is
exp(j*omega*t). Numerical admission limits are implementation limits, not proofs
of approximation error. This module has no IO, arbitrary expressions or imports.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Callable

C0 = 299792458.0
EPS0 = 8.8541878188e-12  # 2022 CODATA; uncertainty is not propagated.
MU0 = 1.0 / (EPS0 * C0 * C0)
ETA0 = MU0 * C0
SCHEMA = "metahz.closed-form-evaluation/v1"


class InputError(ValueError):
    """The request is outside the closed input or physical model contract."""


@dataclass(frozen=True)
class Parameter:
    unit: str
    minimum: float = 1e-12
    maximum: float = 1e12
    default: float | None = None
    kind: str = "number"
    choices: tuple[str, ...] = ()

    def read(self, name: str, value: Any) -> float | int | str:
        if self.kind == "string":
            if type(value) is not str or value not in self.choices:
                raise InputError(f"{name} must be one of {', '.join(self.choices)}")
            return value
        if type(value) not in (int, float) or (self.kind == "integer" and type(value) is not int):
            raise InputError(f"{name} must be a finite {self.kind}; booleans and numeric strings reject")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or not self.minimum <= value <= self.maximum:
            raise InputError(f"{name} must be finite and within [{self.minimum:g}, {self.maximum:g}] {self.unit}")
        return value if self.kind == "integer" else float(value)

    def schema(self) -> dict:
        result = {"type": self.kind, "unit": self.unit}
        if self.kind == "string":
            result["enum"] = list(self.choices)
        else:
            result.update(minimum=self.minimum, maximum=self.maximum)
        if self.default is not None:
            result["default"] = self.default
        return result


@dataclass(frozen=True)
class Evaluator:
    name: str
    exactness: str
    model: str
    parameters: dict[str, Parameter]
    example: dict
    assumptions: tuple[str, ...]
    equations: tuple[str, ...]
    proof: tuple[str, ...]
    extensions: tuple[str, ...]
    references: tuple[str, ...]
    function: Callable[[dict], tuple[dict, dict]]


REL = Parameter("1", 1e-6, 1e6, 1.0)
LENGTH = Parameter("m")
FREQUENCY = Parameter("Hz", 1e-6, 1e18)


def _coulomb(p: dict) -> tuple[dict, dict]:
    epsilon = EPS0 * p["epsilon_r"]
    radius = p["distance_m"]
    potential = p["charge_c"] / (4 * math.pi * epsilon * radius)
    field = potential / radius
    return ({"potential_v": potential, "field_radial_v_m": field},
            {"enclosed_charge_from_gauss_c": 4 * math.pi * radius**2 * epsilon * field})


def _fresnel(p: dict) -> tuple[dict, dict]:
    first, second = p["eta1_ohm"], p["eta2_ohm"]
    reflection = (second - first) / (second + first)
    transmission = 2 * second / (second + first)
    reflectance = reflection**2
    transmittance = 4 * first * second / (first + second)**2
    return ({"electric_reflection": reflection, "electric_transmission": transmission,
             "power_reflectance": reflectance, "power_transmittance": transmittance},
            {"power_sum": reflectance + transmittance,
             "tangential_e_residual": 1 + reflection - transmission,
             "tangential_h_residual_per_ohm": (1 - reflection) / first - transmission / second})


def _coax(p: dict) -> tuple[dict, dict]:
    inner, outer = p["inner_radius_m"], p["outer_radius_m"]
    if outer <= inner:
        raise InputError("outer_radius_m must exceed inner_radius_m")
    # log1p retains precision when the conductor separation is small.
    logarithm = math.log1p((outer - inner) / inner)
    epsilon, mu = EPS0 * p["epsilon_r"], MU0 * p["mu_r"]
    capacitance = 2 * math.pi * epsilon / logarithm
    inductance = mu * logarithm / (2 * math.pi)
    velocity = C0 / math.sqrt(p["epsilon_r"] * p["mu_r"])
    return ({"capacitance_f_m": capacitance, "inductance_h_m": inductance,
             "impedance_ohm": math.sqrt(inductance / capacitance), "phase_velocity_m_s": velocity},
            {"lc_velocity_squared": inductance * capacitance * velocity**2})


def _waveguide(p: dict) -> tuple[dict, dict]:
    m, n, mode = p["m"], p["n"], p["mode"]
    if (m == n == 0) or (mode == "TM" and (m == 0 or n == 0)):
        raise InputError("TE requires at least one nonzero index; TM requires m and n both positive")
    speed = C0 / math.sqrt(p["epsilon_r"] * p["mu_r"])
    kc = math.pi * math.hypot(m / p["width_m"], n / p["height_m"])
    cutoff = speed * kc / (2 * math.pi)
    frequency = p["frequency_hz"]
    omega = 2 * math.pi * frequency
    epsilon, mu = EPS0 * p["epsilon_r"], MU0 * p["mu_r"]
    beta, attenuation, group_velocity, wavelength = 0.0, 0.0, None, None
    if frequency > cutoff:
        factor = math.sqrt((frequency - cutoff) / frequency * (1 + cutoff / frequency))
        beta = omega / speed * factor
        impedance = {"real": omega * mu / beta if mode == "TE" else beta / (omega * epsilon), "imag": 0.0}
        group_velocity, wavelength, state = speed * factor, 2 * math.pi / beta, "propagating"
    elif frequency < cutoff:
        attenuation = kc * math.sqrt((cutoff - frequency) / cutoff * (1 + frequency / cutoff))
        impedance = {"real": 0.0, "imag": omega * mu / attenuation if mode == "TE" else -attenuation / (omega * epsilon)}
        state = "evanescent"
    else:
        impedance = None if mode == "TE" else {"real": 0.0, "imag": 0.0}
        state = "cutoff"
    return ({"cutoff_hz": cutoff, "state": state, "beta_rad_m": beta,
             "attenuation_np_m": attenuation, "wave_impedance_ohm": impedance,
             "group_velocity_m_s": group_velocity, "guide_wavelength_m": wavelength},
            {"dispersion_relative_residual": (beta**2 - attenuation**2 + kc**2 - (omega / speed)**2)
             / max(kc**2, (omega / speed)**2),
             "cutoff_impedance_note": "TE impedance diverges at cutoff and is represented by null"})


def _skin(p: dict) -> tuple[dict, dict]:
    omega = 2 * math.pi * p["frequency_hz"]
    mu, sigma = MU0 * p["mu_r"], p["conductivity_s_m"]
    ratio = sigma / (omega * EPS0 * p["epsilon_r"])
    if ratio < 1000:
        raise InputError("skin_depth requires sigma/(omega*epsilon) >= 1000 for the admitted MQS reduction")
    depth = math.sqrt(2 / (omega * mu * sigma))
    resistance = 1 / (sigma * depth)
    return ({"skin_depth_m": depth, "surface_impedance_ohm": {"real": resistance, "imag": resistance},
             "attenuation_np_m": 1 / depth, "phase_constant_rad_m": 1 / depth},
            {"conduction_to_displacement_ratio": ratio, "field_ratio_one_skin_depth": math.exp(-1),
             "surface_power_per_h_peak_squared_w_m2": resistance / 2})


def _dipole(p: dict) -> tuple[dict, dict]:
    kl = 2 * math.pi * p["frequency_hz"] * p["length_m"] / C0
    if kl > 0.1:
        raise InputError("hertzian_dipole requires k0*length_m <= 0.1 for the prescribed short-current model")
    resistance = ETA0 * kl**2 / (6 * math.pi)
    power = p["current_peak_a"]**2 * resistance / 2
    return ({"radiated_power_w": power, "radiation_resistance_ohm": resistance,
             "directivity": 1.5, "maximum_radiation_intensity_w_sr": power * 3 / (8 * math.pi)},
            {"electrical_length_rad": kl, "peak_to_average_current_square_factor": 0.5})


def _rayleigh(p: dict) -> tuple[dict, dict]:
    radius, epsilon_r = p["radius_m"], p["sphere_epsilon_r"]
    size = 2 * math.pi * p["frequency_hz"] * radius / C0
    internal_size = size * math.sqrt(epsilon_r)
    if max(size, internal_size) > 0.1:
        raise InputError("rayleigh_sphere requires both k0*a <= 0.1 and sqrt(epsilon_r)*k0*a <= 0.1")
    contrast = (epsilon_r - 1) / (epsilon_r + 2)
    efficiency = 8 / 3 * size**4 * contrast**2
    return ({"polarizability_f_m2": 4 * math.pi * EPS0 * radius**3 * contrast,
             "scattering_cross_section_m2": math.pi * radius**2 * efficiency,
             "scattering_efficiency": efficiency},
            {"exterior_size_parameter": size, "interior_size_parameter": internal_size,
             "no_contrast_limit": "epsilon_r = 1 produces zero dipole polarizability and scattering",
             "omitted_terms": "Leading electric dipole only; no finite-size multipoles or dynamic polarizability"})


_EVALUATORS = {
    "coulomb_point": Evaluator(
        "Point-charge potential and radial field", "R", "Electrostatic Poisson reduction in a homogeneous infinite medium; elementary representation",
        {"charge_c": Parameter("C", -1e3, 1e3), "distance_m": LENGTH, "epsilon_r": REL},
        {"charge_c": 1e-9, "distance_m": 0.1},
        ("Point source at the origin; observation excludes the singularity", "Real positive homogeneous permittivity; potential zero at infinity"),
        ("V=q/(4*pi*epsilon*r)", "E_r=q/(4*pi*epsilon*r^2)"),
        ("Integrate Gauss's law over a concentric sphere", "Integrate E_r=-dV/dr with V(infinity)=0; Poisson uniqueness fixes the solution"),
        ("Superpose finitely many charges", "Replace the kernel with a boundary-specific Green function"),
        ("https://farside.ph.utexas.edu/teaching/316/lectures/node17.html",), _coulomb),
    "fresnel_normal": Evaluator(
        "Normal-incidence Fresnel interface", "E0", "Vector Maxwell plane-wave matching at one planar lossless interface",
        {"eta1_ohm": Parameter("ohm", 1e-9, 1e9), "eta2_ohm": Parameter("ohm", 1e-9, 1e9)},
        {"eta1_ohm": ETA0, "eta2_ohm": ETA0 / 1.5},
        ("Real positive wave impedances and semi-infinite homogeneous media", "Electric amplitudes use the same fixed tangential axis; normal incidence; no sheet current"),
        ("r=(eta2-eta1)/(eta2+eta1); t=2*eta2/(eta2+eta1)", "R=r^2; T=(eta1/eta2)*t^2; R+T=1"),
        ("Continuity gives 1+r=t and (1-r)/eta1=t/eta2", "Solve this two-equation system and compare time-averaged normal Poynting fluxes"),
        ("Use polarization-specific admittances at oblique incidence", "Cascade finite layer matrices after choosing passive square-root branches"),
        ("https://farside.ph.utexas.edu/teaching/em/lectures/node104.html",), _fresnel),
    "coax_tem": Evaluator(
        "Ideal coaxial TEM parameters", "E0", "Pure TEM solution between concentric perfect conductors",
        {"inner_radius_m": LENGTH, "outer_radius_m": LENGTH, "epsilon_r": REL, "mu_r": REL},
        {"inner_radius_m": 0.001, "outer_radius_m": 0.0023},
        ("Infinite uniform coax; PEC walls; homogeneous lossless nondispersive fill", "Pure TEM excitation; this API does not establish single-mode operation or finite-line termination behavior"),
        ("C'=2*pi*epsilon/log(b/a); L'=mu*log(b/a)/(2*pi)", "Z0=sqrt(L'/C'); v=1/sqrt(L'*C')"),
        ("Solve radial Laplace potential with prescribed conductor voltage", "Integrate displacement flux and Ampere's azimuthal field; substitute the resulting transverse fields into Maxwell's equations"),
        ("Add finite-line reflection using telegrapher equations", "Conductor loss and higher-order modes require separate models"),
        ("https://ocw.mit.edu/courses/res-6-002-electromagnetic-field-theory-a-problem-solving-approach-spring-2008/bf398fbfc5f77df7e0f14d42b6797e25_MITRES_6_002S08_chapter8.pdf",), _coax),
    "rectangular_waveguide": Evaluator(
        "Rectangular PEC waveguide dispersion", "E0", "Separated vector Maxwell TE/TM eigenmode in a uniform rectangular guide",
        {"width_m": LENGTH, "height_m": LENGTH, "frequency_hz": FREQUENCY,
         "mode": Parameter("1", kind="string", choices=("TE", "TM")),
         "m": Parameter("1", 0, 10000, kind="integer"), "n": Parameter("1", 0, 10000, kind="integer"),
         "epsilon_r": REL, "mu_r": REL},
        {"width_m": 0.02286, "height_m": 0.01016, "frequency_hz": 1e10, "mode": "TE", "m": 1, "n": 0},
        ("Infinite uniform guide; PEC walls; homogeneous positive lossless nondispersive fill", "For +z the spatial factor is exp(-gamma*z), gamma=alpha+j*beta; evanescent branch decays", "At cutoff TE impedance diverges (null); TM impedance is zero; propagating group velocity is not assigned below cutoff"),
        ("kc=pi*sqrt((m/a)^2+(n/b)^2); fc=kc/(2*pi*sqrt(mu*epsilon))", "gamma^2=kc^2-omega^2*mu*epsilon; Z_TE=j*omega*mu/gamma; Z_TM=gamma/(j*omega*epsilon)"),
        ("Separate the transverse Helmholtz equation into sine/cosine eigenfunctions", "PEC boundary conditions quantize the transverse wavenumber; reconstruct transverse fields with Maxwell curls"),
        ("Superpose modes with explicit source overlaps", "Discontinuities require mode matching; finite conductivity changes loss and dispersion"),
        ("https://farside.ph.utexas.edu/teaching/em/lectures/node105.html",), _waveguide),
    "skin_depth": Evaluator(
        "Good-conductor half-space skin depth", "R", "MQS magnetic diffusion with displacement current neglected",
        {"frequency_hz": FREQUENCY, "conductivity_s_m": Parameter("S/m", 1e-12, 1e12), "epsilon_r": REL, "mu_r": REL},
        {"frequency_hz": 1e6, "conductivity_s_m": 5.8e7},
        ("Uniform conducting half-space; real constant positive conductivity, permittivity and permeability", "Admission requires sigma/(omega*epsilon)>=1000; this selected threshold is not a universal approximation-error bound", "exp(j*omega*t) gives Zs=(1+j)/(sigma*delta); no anomalous skin effect or finite-thickness correction"),
        ("delta=sqrt(2/(omega*mu*sigma))", "gamma=(1+j)/delta; Zs=(1+j)/(sigma*delta)"),
        ("Drop displacement current from Ampere's law and combine with Faraday's law", "Select the decaying diffusion root in the conductor and form the tangential E/H ratio"),
        ("Restore displacement current for exact lossy plane-wave propagation", "Use cylindrical Bessel functions for round-wire internal impedance"),
        ("https://farside.ph.utexas.edu/teaching/em/lectures/node102.html",), _skin),
    "hertzian_dipole": Evaluator(
        "Prescribed short-current dipole radiation", "R", "Uniform electrically short prescribed current moment; integrated leading far field",
        {"frequency_hz": FREQUENCY, "current_peak_a": Parameter("A", 0, 1e6), "length_m": LENGTH},
        {"frequency_hz": 1e8, "current_peak_a": 1, "length_m": 0.01},
        ("Vacuum, isolated straight prescribed uniform current; peak current amplitude", "Admission requires k0*l<=0.1; this does not compute the true finite-wire feed current", "Only radiation quantities integrated at infinity; no near-field or input-reactance result"),
        ("Rrad=eta0*(k0*l)^2/(6*pi)", "Prad=Ipeak^2*Rrad/2; Dmax=3/2"),
        ("Expand the retarded potential for an electrically short prescribed source", "Use the transverse 1/r fields and integrate the sin(theta)^2 Poynting pattern over solid angle"),
        ("Retain complete ideal point-dipole near fields", "Integrate an explicitly prescribed extended current; solving the actual wire current needs an integral equation"),
        ("https://farside.ph.utexas.edu/teaching/em/lectures/node94.html",), _dipole),
    "rayleigh_sphere": Evaluator(
        "Rayleigh scattering by a dielectric sphere", "A", "Leading electric dipole in the small exterior and interior size-parameter expansion",
        {"frequency_hz": FREQUENCY, "radius_m": LENGTH, "sphere_epsilon_r": Parameter("1", 1e-6, 1e6)},
        {"frequency_hz": 1e9, "radius_m": 0.001, "sphere_epsilon_r": 2.25},
        ("Homogeneous nonmagnetic positive real dielectric sphere in vacuum", "Requires k0*a<=0.1 and sqrt(epsilon_r)*k0*a<=0.1; no lossy/plasmonic spheres", "Leading sigma scales as k0^4*a^6; finite-size corrections are omitted, not an exact Mie result"),
        ("alpha=4*pi*epsilon0*a^3*(epsilon_r-1)/(epsilon_r+2)", "sigma=(8*pi/3)*k0^4*a^6*((epsilon_r-1)/(epsilon_r+2))^2"),
        ("Match the static l=1 potentials and displacement flux at the spherical interface", "Use the induced dipole's radiation and divide integrated scattered power by incident intensity"),
        ("Expand the Mie coefficients to include dynamic dipole and higher multipoles", "Use full Mie series when either size parameter is no longer small"),
        ("https://web2.ph.utexas.edu/~vadim/Classes/2024f-emt/polscat.pdf",), _rayleigh),
}


def _lookup(evaluator_id: str) -> Evaluator:
    if type(evaluator_id) is not str or evaluator_id not in _EVALUATORS:
        raise InputError("Unknown evaluator; call list_evaluators() for the closed supported set")
    return _EVALUATORS[evaluator_id]


def list_evaluators() -> list[dict]:
    """Return fresh discovery records; no formula is executed."""
    return [{"id": key, "name": item.name, "exactness_class": item.exactness} for key, item in _EVALUATORS.items()]


def describe(evaluator_id: str) -> dict:
    """Describe the SI request schema, derivation, scope and expansion directions."""
    item = _lookup(evaluator_id)
    return {"schema": SCHEMA, "id": evaluator_id, "name": item.name,
            "exactness_class": item.exactness, "model": item.model,
            "conventions": {"units": "SI", "time": "exp(j*omega*t)", "amplitudes": "peak"},
            "input_schema": {"type": "object", "additionalProperties": False,
                             "required": [key for key, value in item.parameters.items() if value.default is None],
                             "properties": {key: value.schema() for key, value in item.parameters.items()}},
            "example_request": {"evaluator": evaluator_id, "inputs": deepcopy(item.example)},
            "assumptions": list(item.assumptions), "equations": list(item.equations),
            "proof_outline": list(item.proof), "extensions": list(item.extensions),
            "references": list(item.references),
            "constants": {"c0_m_s": C0, "epsilon0_f_m": EPS0, "mu0_h_m": MU0,
                          "source": "https://physics.nist.gov/cuu/pdf/all.pdf",
                          "note": "2022 CODATA epsilon0 rounded as published; mu0=1/(epsilon0*c0^2); uncertainty not propagated"}}


def describe_catalog() -> dict:
    """Return the portable static schema document, without claiming installation."""
    return {
        "schema": "metahz.closed-form-evaluator-catalog/v1",
        "scope": "Source API and independently started local numerical service; website publication does not install a runtime",
        "launch": {"working_directory": "python", "command": "node ../scripts/run-python311.js -m metaclaw_core.closed_form serve --port 8517",
                   "bind_address": "127.0.0.1", "default_port": 8517},
        "execution": {"method": "POST", "url": "http://127.0.0.1:8517/api/closed-form/v1/evaluate",
                      "content_type": "application/yaml", "max_request_bytes": 16384,
                      "request_keys": ["evaluator", "inputs"], "response_schema": SCHEMA,
                      "python_import": "from metaclaw_core.closed_form import evaluate, describe, list_evaluators",
                      "python_call": "evaluate(evaluator_id, inputs)",
                      "error_statuses": {"400": "Malformed YAML or request framing", "403": "Host or Origin not admitted",
                                         "404": "Unknown route or evaluator description", "408": "Body timeout",
                                         "411": "Content-Length required; transfer encoding unsupported", "413": "Body too large",
                                         "415": "Unsupported content type", "422": "Invalid model or inputs"}},
        "evaluators": [describe(item["id"]) for item in list_evaluators()],
        "evidence_scope": "Analytical implementation and documented limits only; no native solve, convergence or experimental certificate",
    }


def evaluate(evaluator_id: str, inputs: dict) -> dict:
    """Evaluate only a named formula after strict scalar SI input admission.

    InputError covers unsupported fields, types, nonfinite/range values, invalid
    mode indices and approximation-domain violations. Caller data is not mutated.
    """
    item = _lookup(evaluator_id)
    if type(inputs) is not dict or any(type(key) is not str for key in inputs):
        raise InputError("inputs must be an object with string keys")
    if set(inputs) - set(item.parameters):
        raise InputError("Unsupported input fields: " + ", ".join(sorted(set(inputs) - set(item.parameters))))
    values = {}
    for name, parameter in item.parameters.items():
        if name not in inputs and parameter.default is None:
            raise InputError(f"Missing required input: {name}")
        values[name] = parameter.read(name, inputs.get(name, parameter.default))
    try:
        outputs, checks = item.function(values)
    except (OverflowError, ZeroDivisionError) as error:
        raise InputError("Parameters exceed stable floating-point evaluation bounds") from error

    def finite(value: Any) -> bool:
        if isinstance(value, dict):
            return all(finite(child) for child in value.values())
        return type(value) is not float or math.isfinite(value)

    if not finite(outputs) or not finite(checks):
        raise InputError("Parameters produce a nonfinite result")
    return {"schema": SCHEMA, "evaluator": evaluator_id, "exactness_class": item.exactness,
            "model": item.model, "conventions": {"units": "SI", "time": "exp(j*omega*t)", "amplitudes": "peak"},
            "inputs": values, "outputs": outputs, "checks": checks,
            "assumptions": list(item.assumptions),
            "evidence_scope": "Analytic formula evaluation and stated consistency quantities; no native solve or experimental validation"}
