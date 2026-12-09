"""Shared RF calculator input templates and deterministic validated dispatch.

Forms and language interpretation consume the same JSON Schema catalogue.
Equations remain in rf_calc; this module only validates and normalizes inputs.
"""
from __future__ import annotations

from copy import deepcopy
import inspect
from metaclaw_core import yaml_io
import math
from typing import Any

from simulation.rf_calc import CALCULATORS, METALS


class CalculatorInputError(ValueError):
    """Actionable invalid or missing calculator inputs, safe for API callers."""

    def __init__(self, message: str, missing_inputs: list[str] | None = None):
        super().__init__(message)
        self.missing_inputs = list(missing_inputs or [])
        self.missing = self.missing_inputs


def _number(title, unit=None, *, minimum=None, maximum=None, positive=False):
    result = {"type": "number", "title": title}
    if unit:
        result["unit"] = unit
    if minimum is not None:
        result["minimum"] = minimum
    if maximum is not None:
        result["maximum"] = maximum
    if positive:
        result["exclusiveMinimum"] = 0
    return result


def _integer(title, minimum=1, maximum=4096):
    return {"type": "integer", "title": title, "minimum": minimum, "maximum": maximum}


def _choice(title, values):
    return {"type": "string", "title": title, "enum": list(values)}


def _object(properties, required):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


_PROPERTIES = {
    "eps_r": _number("Relative permittivity", minimum=1, maximum=1000),
    "z0": _number("Reference impedance", "ohm", positive=True),
    "z0_target": _number("Target impedance", "ohm", positive=True),
    "target_ohm": _number("Target impedance", "ohm", minimum=.001, maximum=10000),
    "solve_for": _choice("Dimension to solve", ["width", "gap"]),
    "topology": _choice("Matching topology (L only)", ["L"]),
    "filter_type": _choice("Filter type", ["lowpass", "highpass", "bandpass", "bandstop"]),
    "response": _choice("Prototype response", ["butterworth", "chebyshev"]),
    "order": _integer("Filter order", maximum=9),
    "metal": _choice("Conductor", METALS),
    "model": _choice("Indoor environment", ["InH", "office", "residential", "commercial"]),
    "n_elements": _integer("Number of elements"),
    "n_rows": _integer("Rows", maximum=128),
    "n_cols": _integer("Columns", maximum=128),
    "n_floors": _integer("Floors penetrated", minimum=0, maximum=100),
    "n_chirps": _integer("Chirps", maximum=1000000),
    "spacing_wl": _number("Element spacing", "wavelength", positive=True, maximum=100),
    "element_efficiency": _number("Element efficiency", minimum=0, maximum=1, positive=True),
    "vswr": _number("Voltage standing-wave ratio", minimum=1),
    "return_loss_db": _number("Return loss", "dB", minimum=0, maximum=300),
    "gamma": _number("Reflection coefficient magnitude", minimum=0, maximum=1),
    "watts": _number("Power", "W", positive=True),
    "pt_w": _number("Transmit power", "W", positive=True),
    "rcs_m2": _number("Radar cross section", "m²", positive=True),
    "temp_k": _number("Temperature", "K", positive=True),
    "velocity_mps": _number("Radial velocity", "m/s", minimum=-299792458, maximum=299792458),
    "z_load": {"title": "Load impedance", **_object({
        "real": _number("Resistance", "ohm", positive=True),
        "imag": _number("Reactance", "ohm")}, ["real", "imag"])},
    "stages": {"type": "array", "title": "Noise cascade stages", "minItems": 1,
               "maxItems": 32, "items": _object({
                   "name": {"type": "string", "title": "Stage name", "default": "Stage", "maxLength": 120},
                   "gain_db": _number("Gain", "dB", minimum=-100, maximum=100),
                   "nf_db": _number("Noise figure", "dB", minimum=0, maximum=100)}, ["gain_db", "nf_db"])},
    "angles_deg": {"type": "array", "title": "Scan angles", "unit": "deg",
                   "minItems": 1, "maxItems": 721,
                   "items": _number("Angle", "deg", minimum=-90, maximum=90),
                   "default": list(range(-90, 91))},
}
for _name, _title in (("w_mm", "Trace width"), ("width_mm", "Trace width"),
                      ("gap_mm", "Gap"), ("h_mm", "Substrate height"),
                      ("height_mm", "Substrate height"), ("wavelength_mm", "Wavelength"),
                      ("minimum_mm", "Minimum synthesis dimension"),
                      ("maximum_mm", "Maximum synthesis dimension")):
    _PROPERTIES[_name] = _number(_title, "mm", positive=True)
_PROPERTIES["t_mm"] = _number("Conductor thickness", "mm", minimum=0)
for _name, _title in (("freq_ghz", "Frequency"), ("center_freq_ghz", "Center frequency"),
                      ("bw_ghz", "Bandwidth"), ("bandwidth_ghz", "Bandwidth")):
    _PROPERTIES[_name] = _number(_title, "GHz", positive=True)
for _name, _title in (("bw_hz", "Bandwidth"), ("bandwidth_hz", "Bandwidth")):
    _PROPERTIES[_name] = _number(_title, "Hz", positive=True)
for _name, _title in (("distance_m", "Distance"), ("ht_m", "Transmit antenna height"),
                      ("hr_m", "Receive antenna height")):
    _PROPERTIES[_name] = _number(_title, "m", positive=True)
_PROPERTIES["chirp_duration_us"] = _number("Chirp duration", "µs", positive=True)
for _name in ("theta_steer_deg", "theta_scan_deg", "theta_in_deg", "theta_out_deg"):
    _PROPERTIES[_name] = _number(_name.removesuffix("_deg").replace("_", " ").title(),
                                 "deg", minimum=-90, maximum=90)
for _name in ("phi_in_deg", "phi_out_deg", "angle_deg"):
    _PROPERTIES[_name] = _number(_name.removesuffix("_deg").replace("_", " ").title(),
                                 "deg", minimum=-360, maximum=360)
for _name, _title, _unit in (
    ("tx_power_dbm", "Transmit power", "dBm"), ("dbm", "Power", "dBm"),
    ("tx_gain_dbi", "Transmit antenna gain", "dBi"), ("rx_gain_dbi", "Receive antenna gain", "dBi"),
    ("gt_dbi", "Transmit antenna gain", "dBi"), ("gr_dbi", "Receive antenna gain", "dBi"),
    ("snr_db", "Signal to noise ratio", "dB"), ("snr_min_db", "Required SNR", "dB"),
    ("ris_gain_db", "RIS gain", "dB")):
    _PROPERTIES[_name] = _number(_title, _unit, minimum=-300, maximum=300)
for _name in ("cable_loss_db", "fade_margin_db", "misc_loss_db", "nf_db", "losses_db", "ripple_db"):
    _PROPERTIES[_name] = _number(_name.removesuffix("_db").replace("_", " ").title(),
                                 "dB", minimum=0, maximum=300)

_EXAMPLES = {
    "grounded_coplanar_waveguide": {"width_mm":1.5,"gap_mm":.3,"height_mm":1.6,"eps_r":4.4},
    "grounded_coplanar_synthesis": {"target_ohm":50,"gap_mm":.3,"height_mm":1.6,"eps_r":4.4,"solve_for":"width"},
    "microstrip_impedance": {"w_mm":1.2,"h_mm":1.6,"eps_r":4.4,"freq_ghz":2.4},
    "microstrip_width": {"z0_target":50,"h_mm":1.6,"eps_r":4.4},
    "impedance_matching": {"z_load":{"real":30,"imag":15},"freq_ghz":2.4},
    "free_space_path_loss": {"freq_ghz":2.4,"distance_m":100},
    "link_budget": {"tx_power_dbm":20,"tx_gain_dbi":6,"rx_gain_dbi":6,"freq_ghz":5.8,"distance_m":100},
    "noise_figure_cascade": {"stages":[{"name":"LNA","gain_db":15,"nf_db":1.2},{"name":"Mixer","gain_db":-6,"nf_db":8}]},
    "filter_synthesis": {"filter_type":"lowpass","response":"butterworth","order":3,"freq_ghz":2.4},
    "wavelength_freq": {"freq_ghz":60}, "skin_depth": {"freq_ghz":1},
    "radar_range": {"pt_w":1000,"gt_dbi":30,"gr_dbi":30,"freq_ghz":10,"rcs_m2":1},
    "vswr_return_loss": {"vswr":2}, "dbm_watts": {"dbm":20},
    "thermal_noise": {"bw_hz":1000000},
    "array_factor": {"n_elements":8,"spacing_wl":.5,"theta_steer_deg":0,"theta_scan_deg":20},
    "beam_pattern_cut": {"n_elements":8,"spacing_wl":.5,"theta_steer_deg":0},
    "shannon_capacity": {"bandwidth_hz":20000000,"snr_db":10},
    "doppler_shift": {"freq_ghz":10,"velocity_mps":30},
    "ris_phase_profile": {"n_rows":8,"n_cols":8,"spacing_wl":.5,"theta_in_deg":0,"phi_in_deg":0,"theta_out_deg":30,"phi_out_deg":0},
    "itu_indoor_path_loss": {"freq_ghz":2.4,"distance_m":10},
    "two_ray_path_loss": {"freq_ghz":2.4,"distance_m":100,"ht_m":2,"hr_m":1.5},
    "thermal_noise_sensitivity": {"bandwidth_hz":1000000,"nf_db":5,"snr_min_db":10},
    "fmcw_range_resolution": {"bandwidth_ghz":1},
    "fmcw_velocity_resolution": {"center_freq_ghz":77,"chirp_duration_us":100,"n_chirps":128},
    "friis_transmission": {"tx_power_dbm":20,"gt_dbi":6,"gr_dbi":6,"freq_ghz":2.4,"distance_m":100},
    "ris_element_gain": {"n_rows":16,"n_cols":16},
}
_CONVERSIONS = {"wavelength_freq": ["freq_ghz", "wavelength_mm"],
                "vswr_return_loss": ["vswr", "return_loss_db", "gamma"],
                "dbm_watts": ["dbm", "watts"]}
_REQUIRE_EXPLICIT = {"microstrip_impedance": ["freq_ghz"], "impedance_matching": ["freq_ghz"],
                     "filter_synthesis": ["filter_type", "response", "order", "freq_ghz"]}


def _build_catalog():
    entries = {}
    for identifier, calculator in CALCULATORS.items():
        properties, required = {}, []
        for name, argument in inspect.signature(calculator["fn"]).parameters.items():
            properties[name] = deepcopy(_PROPERTIES[name])
            if argument.default is inspect.Parameter.empty or name in _REQUIRE_EXPLICIT.get(identifier, []):
                required.append(name)
            elif argument.default is not None:
                properties[name]["default"] = deepcopy(argument.default)
        if identifier.startswith("grounded_coplanar"):
            for name, prop in properties.items():
                if name.endswith("_mm"):
                    prop.update(minimum=1e-6, maximum=1000)
        schema = _object(properties, required)
        if identifier in _CONVERSIONS:
            schema["oneOf"] = [{"required":[name]} for name in _CONVERSIONS[identifier]]
        if identifier == "grounded_coplanar_synthesis":
            gap_mode = {"properties":{"solve_for":{"const":"gap"}}, "required":["solve_for"]}
            schema["allOf"] = [
                {"if":{"not":gap_mode}, "then":{"required":["gap_mm"], "not":{"required":["width_mm"]}}},
                {"if":gap_mode, "then":{"required":["width_mm"], "not":{"required":["gap_mm"]}}}]
        if identifier == "filter_synthesis":
            properties["bw_ghz"].pop("default", None)
            schema["allOf"] = [{"if":{"properties":{"filter_type":{"enum":["bandpass","bandstop"]}}},
                                "then":{"required":["bw_ghz"]}}]
        description = calculator["desc"]
        if identifier == "impedance_matching":
            description = "Existing L-network matching approximation; Pi/Tee are not implemented. Reported ideal S11 is an assumption, not a solved network response."
        if identifier.startswith("microstrip"):
            description += ". Existing model assumes copper conductivity and loss tangent 0.02; inverse width uses 1 GHz."
        entry = {"id":identifier,"title":identifier.replace("_", " ").title(),
                 "description":description,"parameters":schema,"example":deepcopy(_EXAMPLES[identifier])}
        entries[identifier] = entry
    return entries


_CATALOG = _build_catalog()


def public_catalog() -> list[dict[str, Any]]:
    """Return detached JSON Schema templates; callers cannot mutate dispatch."""
    return deepcopy(list(_CATALOG.values()))


def _validate(value, schema, path, defaulted):
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict):
            raise CalculatorInputError(f"{path} must be a JSON object")
        unknown = [str(name) for name in value if name not in schema["properties"]]
        if unknown:
            raise CalculatorInputError(f"Unknown {path} field(s): {', '.join(unknown)}")
        missing = [name for name in schema.get("required", []) if name not in value]
        if missing:
            fields = [f"{path}.{name}" if path != "params" else name for name in missing]
            raise CalculatorInputError("Please provide " + ", ".join(fields), fields)
        result = {}
        for name, item in schema["properties"].items():
            child = name if path == "params" else f"{path}.{name}"
            if name in value:
                result[name] = _validate(value[name], item, child, defaulted)
            elif "default" in item:
                result[name] = deepcopy(item["default"])
                defaulted.append(child)
        return result
    if kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalculatorInputError(f"{path} must be a {kind}; use the declared canonical unit")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise CalculatorInputError(f"{path} must be finite")
        if kind == "integer" and int(value) != value:
            raise CalculatorInputError(f"{path} must be an integer")
        for bound, comparison, label in (("minimum",lambda a,b:a<b,"at least"),
                                          ("exclusiveMinimum",lambda a,b:a<=b,"greater than"),
                                          ("maximum",lambda a,b:a>b,"at most")):
            if bound in schema and comparison(value, schema[bound]):
                raise CalculatorInputError(f"{path} must be {label} {schema[bound]}")
        return int(value) if kind == "integer" else value
    if kind == "string":
        if not isinstance(value, str):
            raise CalculatorInputError(f"{path} must be a string")
        if "enum" in schema and value not in schema["enum"]:
            raise CalculatorInputError(f"{path} must be one of {', '.join(schema['enum'])}")
        if len(value) > schema.get("maxLength", 1024):
            raise CalculatorInputError(f"{path} is too long")
        return value
    if kind == "array":
        if not isinstance(value, list):
            raise CalculatorInputError(f"{path} must be an array")
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 1024):
            raise CalculatorInputError(f"{path} must contain {schema.get('minItems', 0)} to {schema.get('maxItems', 1024)} items")
        return [_validate(item, schema["items"], f"{path}[{index}]", defaulted)
                for index, item in enumerate(value)]
    raise RuntimeError("Unsupported catalogue schema type")


def execute_calculator(identifier: str, params: dict[str, Any]) -> dict[str, Any]:
    """Validate shared templates, invoke existing equations, retain input evidence."""
    if not isinstance(identifier, str) or identifier not in _CATALOG:
        raise CalculatorInputError("Unknown calculator; choose an id from the calculator catalogue")
    defaulted = []
    normalized = _validate(params, _CATALOG[identifier]["parameters"], "params", defaulted)
    if identifier in _CONVERSIONS:
        alternatives = _CONVERSIONS[identifier]
        supplied = [name for name in alternatives if name in normalized]
        if len(supplied) != 1:
            raise CalculatorInputError("Provide exactly one of " + ", ".join(alternatives),
                                       alternatives if not supplied else [])
    if identifier == "grounded_coplanar_synthesis":
        solved = normalized["solve_for"] + "_mm"
        fixed = "gap_mm" if normalized["solve_for"] == "width" else "width_mm"
        if fixed not in normalized:
            raise CalculatorInputError(f"Please provide {fixed} for {normalized['solve_for']} synthesis", [fixed])
        if solved in normalized:
            raise CalculatorInputError(f"Omit {solved}; it is the dimension being solved")
        if normalized["minimum_mm"] >= normalized["maximum_mm"]:
            raise CalculatorInputError("minimum_mm must be smaller than maximum_mm")
    if identifier == "filter_synthesis":
        if normalized["filter_type"] in ("bandpass", "bandstop"):
            if "bw_ghz" not in normalized:
                raise CalculatorInputError("Please provide bw_ghz for bandpass/bandstop synthesis", ["bw_ghz"])
            if normalized["bw_ghz"] >= 2 * normalized["freq_ghz"]:
                raise CalculatorInputError("bw_ghz must be smaller than 2 * freq_ghz")
        if normalized["response"] == "chebyshev" and normalized["ripple_db"] <= 0:
            raise CalculatorInputError("ripple_db must be positive for Chebyshev synthesis")
    arguments = deepcopy(normalized)
    if identifier == "impedance_matching":
        load = arguments["z_load"]
        if load["real"] == arguments["z0"]:
            raise CalculatorInputError("The existing L-network approximation does not support equal load and reference resistances")
        arguments["z_load"] = complex(load["real"], load["imag"])
    try:
        result = CALCULATORS[identifier]["fn"](**arguments)
        if not isinstance(result, dict):
            raise CalculatorInputError("Calculator did not produce a result object")
        if result.get("error"):
            raise CalculatorInputError(str(result["error"]))
        yaml_io.dumps(result)
    except CalculatorInputError:
        raise
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise CalculatorInputError(f"Inputs are outside the supported {identifier} calculation range: {exc}") from exc
    result = dict(result)
    if identifier == "microstrip_width" and abs(result["Z0_ohm"] - normalized["z0_target"]) > .011:
        raise CalculatorInputError("Target impedance is not reachable within the existing microstrip width search bounds (0.01 to 100 mm)")
    result.setdefault("calculator", identifier)
    result.setdefault("status", "calculated")
    result["submitted_inputs"] = normalized
    result["defaulted_inputs"] = defaulted
    return result
