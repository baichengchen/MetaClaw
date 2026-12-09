"""PyAEDT mapping executed only inside a disposable native worker process."""
from __future__ import annotations

import importlib.metadata
import math
from pathlib import Path
import re
from types import SimpleNamespace

from .discovery import REVIEWED_PYAEDT_VERSION
from .spec import (ENGINE, MAX_NETLIST_BYTES, MAX_RESPONSE_POINTS, MIN_VERSIONS,
                   NuhertzError, band_edges, validate_spec)


def _vendor_api():
    # Do not move these imports into the web server or discovery path. PyAEDT
    # maintains a process-global design and FilterSolutions DLL singleton.
    import ansys.aedt.core.filtersolutions as fs
    from ansys.aedt.core import settings
    from ansys.aedt.core.filtersolutions_core import _dll_interface
    from ansys.aedt.core.filtersolutions_core.attributes import FilterClass, FilterType, PassbandDefinition
    from ansys.aedt.core.filtersolutions_core.distributed_topology import TopologyType
    from ansys.aedt.core.filtersolutions_core.export_to_aedt import SubstrateResistivity, SubstrateType
    from ansys.aedt.core.filtersolutions_core.ideal_response import SParametersResponseColumn
    from ansys.aedt.core.internal.aedt_versions import aedt_versions

    settings.enable_error_handler = False
    settings.enable_screen_logs = False
    settings.enable_file_logs = False
    return SimpleNamespace(fs=fs, FilterClass=FilterClass, FilterType=FilterType,
                           PassbandDefinition=PassbandDefinition, TopologyType=TopologyType,
                           SubstrateType=SubstrateType, SubstrateResistivity=SubstrateResistivity,
                           SParametersResponseColumn=SParametersResponseColumn,
                           installed_versions=aedt_versions.installed_versions,
                           dll_interface=_dll_interface,
                           pyaedt_version=importlib.metadata.version("pyaedt"))


def _native_require(value, message):
    if not value:
        raise NuhertzError("native_result_invalid", message, 502)


def _quantity(value, dimension):
    # Getter strings may use abbreviated engineering suffixes or full units.
    match = re.fullmatch(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zΩµ]*)\s*", str(value))
    _native_require(match is not None, "Nuhertz returned an unreadable parameter value.")
    units = {"scalar": {"": 1, "db": 1},
             "ohm": {"": 1, "ohm": 1, "ohms": 1, "ω": 1},
             "frequency": {"": 1, "hz": 1, "k": 1e3, "khz": 1e3, "m": 1e6, "mhz": 1e6,
                           "g": 1e9, "ghz": 1e9, "t": 1e12, "thz": 1e12},
             "length": {"m": 1, "cm": .01, "mm": .001, "um": 1e-6, "µm": 1e-6,
                        "mil": 25.4e-6, "mils": 25.4e-6, "in": .0254}}
    suffix = match[2].lower()
    _native_require(suffix in units[dimension], "Nuhertz returned unexpected parameter units.")
    result = float(match[1]) * units[dimension][suffix]
    _native_require(math.isfinite(result), "Nuhertz returned a nonfinite parameter.")
    return result


def _assign(owner, name, value, *, expected=None, dimension=None):
    setattr(owner, name, value)
    actual = getattr(owner, name)
    if dimension:
        actual_number = _quantity(actual, dimension)
        desired = expected if expected is not None else _quantity(value, dimension)
        matches = math.isclose(actual_number, desired, rel_tol=1e-6, abs_tol=1e-12)
    else:
        matches = actual == value
    _native_require(matches, f"Nuhertz did not retain requested {name}.")


def _verify_after_synthesis(design, spec, api):
    """Re-read bound inputs after topology selection and native synthesis."""
    attributes = design.attributes
    for name, value in (("filter_class", api.FilterClass.BAND_PASS),
                        ("filter_type", getattr(api.FilterType, spec["filter_type"].upper())),
                        ("filter_order", spec["order"]), ("arith_symmetry", False),
                        ("asymmetric", False), ("pass_band_definition", api.PassbandDefinition.CENTER_FREQUENCY)):
        _native_require(getattr(attributes, name) == value, f"Nuhertz synthesis changed {name}.")
    numeric = [(attributes, "pass_band_center_frequency", spec["f0_hz"], "frequency"),
               (attributes, "pass_band_width_frequency", spec["bw_hz"], "frequency"),
               (design.topology, "source_resistance", spec["z0"], "ohm"),
               (design.topology, "load_resistance", spec["z0"], "ohm")]
    if "ripple_db" in spec:
        numeric.append((attributes, "pass_band_ripple", spec["ripple_db"], "scalar"))
    if spec["design_kind"] == "distributed":
        values, substrate = spec["substrate"], design.substrate
        numeric.extend([(substrate, "substrate_er", values["er"], "scalar"),
                        (substrate, "substrate_loss_tangent", values["tand"], "scalar"),
                        (substrate, "substrate_dielectric_height", values["h_mm"] * .001, "length"),
                        (substrate, "substrate_conductor_thickness", values["metal_thickness_um"] * 1e-6, "length")])
        _native_require(design.topology.topology_type == api.TopologyType.PARALLEL_EDGE_COUPLED and
                        substrate.substrate_type == api.SubstrateType.MICROSTRIP and
                        substrate.substrate_resistivity == api.SubstrateResistivity.COPPER and
                        substrate.substrate_cover_height_enabled is False,
                        "Nuhertz synthesis changed the topology or substrate implementation.")
    for owner, name, value, dimension in numeric:
        _native_require(math.isclose(_quantity(getattr(owner, name), dimension), value, rel_tol=1e-6, abs_tol=1e-12),
                        f"Nuhertz synthesis changed {name}.")


def _configure(design, spec, api):
    attributes = design.attributes
    _assign(attributes, "filter_class", api.FilterClass.BAND_PASS)
    _assign(attributes, "filter_type", getattr(api.FilterType, spec["filter_type"].upper()))
    _assign(attributes, "filter_order", spec["order"])
    _assign(attributes, "asymmetric", False)
    if spec["design_kind"] == "distributed":
        # The 2025 R2 distributed DLL rejects this inapplicable setter. Its
        # native default must already be False; verify it now and again after
        # synthesis rather than writing an option this topology cannot change.
        _native_require(attributes.arith_symmetry is False,
                        "Nuhertz distributed design is not using geometric band-pass symmetry.")
    else:
        _assign(attributes, "arith_symmetry", False)
    _assign(attributes, "pass_band_definition", api.PassbandDefinition.CENTER_FREQUENCY)
    _assign(attributes, "pass_band_center_frequency", f"{spec['f0_hz']:.15g} Hz", dimension="frequency")
    _assign(attributes, "pass_band_width_frequency", f"{spec['bw_hz']:.15g} Hz", dimension="frequency")
    if spec["filter_type"] == "chebyshev_i":
        _assign(attributes, "pass_band_ripple", f"{spec['ripple_db']:.15g} dB", dimension="scalar")
    topology = design.topology
    if spec["design_kind"] == "lumped":
        for option in ("bridge_t", "bridge_t_low", "bridge_t_high", "equal_inductors", "equal_capacitors",
                       "equal_legs", "high_low_pass", "high_low_pass_min_ind", "zig_zag", "min_ind",
                       "min_cap", "trap_topology", "match_impedance", "complex_termination"):
            _assign(topology, option, False)
        _assign(topology, "first_shunt", False)
    else:
        _assign(topology, "topology_type", api.TopologyType.PARALLEL_EDGE_COUPLED)
        # first_shunt applies to translation/coupled-segment topologies only;
        # the native API rejects its getter for parallel edge coupling.
        _assign(topology, "quick_optimize", False)
        substrate = design.substrate
        values = spec["substrate"]
        _assign(substrate, "substrate_type", api.SubstrateType.MICROSTRIP)
        _assign(substrate, "substrate_er", f"{values['er']:.15g}", dimension="scalar")
        _assign(substrate, "substrate_loss_tangent", f"{values['tand']:.15g}", dimension="scalar")
        _assign(substrate, "substrate_resistivity", api.SubstrateResistivity.COPPER)
        _assign(substrate, "substrate_dielectric_height", f"{values['h_mm']:.15g} mm", dimension="length")
        _assign(substrate, "substrate_conductor_thickness", f"{values['metal_thickness_um']:.15g} um", dimension="length")
        _assign(substrate, "substrate_cover_height_enabled", False)
    _assign(topology, "source_resistance", f"{spec['z0']:.15g}", dimension="ohm")
    _assign(topology, "load_resistance", f"{spec['z0']:.15g}", dimension="ohm")


def _ideal_prototype_spec(spec):
    """Bind the native LC ideal prototype to every requested filter attribute."""
    values = {key: value for key, value in spec.items() if key != "substrate"}
    values.update(design_kind="lumped", topology="ladder")
    return validate_spec(values)


def _extract_ideal(design, spec, api, version):
    lower, upper = band_edges(spec)
    limits = {"minimum_frequency": f"{lower / 2:.15g} Hz", "maximum_frequency": f"{upper * 2:.15g} Hz"}
    try:
        f21, s21 = design.ideal_response.s_parameters(api.SParametersResponseColumn.S21_DB, **limits)
        f11, s11 = design.ideal_response.s_parameters(api.SParametersResponseColumn.S11_DB, **limits)
    except RuntimeError as exc:
        if "S parameters data is not available for diplexer filters" in str(exc):
            raise NuhertzError("native_failure", f"Nuhertz {version} rejected native band-pass ideal response extraction; no replacement curve was generated.", 502) from exc
        raise
    f21, f11 = list(f21), list(f11)
    _native_require(f21 == f11, "Nuhertz S11 and S21 frequency grids differ.")
    _verify_after_synthesis(design, spec, api)
    return {"f_hz": f21, "s11_db": list(s11), "s21_db": list(s21)}


def validate_native_result(result, spec, version):
    """Validate transport/provenance and finite arrays; no physics admission."""
    _native_require(type(result) is dict and result.get("success") is True and result.get("engine") == ENGINE,
                    "Native worker returned an invalid result envelope.")
    _native_require(result.get("spec") == spec and result.get("geometry") is None and
                    result.get("solver_execution_verified") is True and result.get("result_semantics_verified") is False,
                    "Native worker returned an unbound result or unsupported evidence claim.")
    native = result.get("native", {})
    _native_require(type(native) is dict and native.get("aedt_version") == version and
                    native.get("api_version") == version and native.get("design_kind") == spec["design_kind"],
                    "Native result version or design kind differs from the requested run.")
    response_source = "nuhertz_lumped_ideal_prototype" if spec["design_kind"] == "distributed" else "nuhertz_lumped_ideal_response"
    _native_require(native.get("response_source") == response_source and
                    native.get("response_design_kind") == "lumped" and native.get("response_aedt_version") == version and
                    native.get("response_spec") == _ideal_prototype_spec(spec),
                    "Native ideal response provenance differs from the requested filter prototype.")
    netlist = native.get("netlist")
    _native_require(isinstance(netlist, str) and netlist.strip() and
                    len(netlist.encode("utf-8")) <= MAX_NETLIST_BYTES,
                    "Nuhertz returned an empty or oversized netlist.")
    response = result.get("response_ideal", {})
    _native_require(type(response) is dict and set(response) == {"f_hz", "s11_db", "s21_db"},
                    "Nuhertz ideal response has an invalid shape.")
    arrays = [response.get(key) for key in ("f_hz", "s11_db", "s21_db")]
    _native_require(all(type(array) is list for array in arrays) and
                    3 <= len(arrays[0]) <= MAX_RESPONSE_POINTS and
                    len({len(array) for array in arrays}) == 1,
                    "Nuhertz ideal response is empty, unaligned or oversized.")
    _native_require(all(type(value) in (int, float) and math.isfinite(value) for array in arrays for value in array),
                    "Nuhertz ideal response contains nonfinite or nonnumeric values.")
    frequency = arrays[0]
    _native_require(frequency[0] > 0 and all(a < b for a, b in zip(frequency, frequency[1:])),
                    "Nuhertz ideal response frequency must be positive and strictly increasing.")
    lower, upper = band_edges(spec)
    _native_require(frequency[0] <= lower and frequency[-1] >= upper,
                    "Nuhertz ideal response does not cover the requested band.")
    _native_require(type(result.get("warnings")) is list and all(isinstance(item, str) for item in result["warnings"]),
                    "Nuhertz warnings are malformed.")
    return result


def synthesize(raw, runtime, *, api=None):
    """Run the actual native API. Called only by worker, or with a test double."""
    spec = validate_spec(raw)
    version = runtime.aedt_version
    _native_require(re.fullmatch(r"20\d{2}\.[12]", version) is not None and
                    tuple(map(int, version.split("."))) >= tuple(map(int, MIN_VERSIONS[spec["design_kind"]].split("."))),
                    "Unsupported native version requested.")
    api = api or _vendor_api()
    _native_require(api.pyaedt_version == REVIEWED_PYAEDT_VERSION, "Worker PyAEDT version differs from the reviewed runtime.")
    root = api.installed_versions.get(version)
    _native_require(root and Path(root).resolve() == runtime.aedt_root.resolve(),
                    "PyAEDT resolved a different AEDT installation.")
    design = None
    try:
        response_spec = _ideal_prototype_spec(spec)
        response = None
        if spec["design_kind"] == "distributed":
            # The 2025 R2 DLL rejects band-pass S-parameter queries while in
            # distributed mode. Its native lumped ideal prototype supports
            # the same band-pass attributes. Compute that explicitly labelled
            # ideal response first, and close it before opening the physical
            # distributed synthesis design. No analytical fallback is used.
            prototype = None
            try:
                prototype = api.fs.LumpedDesign(version=version)
                _native_require(api.dll_interface().api_version() == version,
                                "Loaded FilterSolutions prototype API version differs from the selected installation.")
                _configure(prototype, response_spec, api)
                response = _extract_ideal(prototype, response_spec, api, version)
            finally:
                if prototype is not None:
                    prototype.close()
        factory = api.fs.LumpedDesign if spec["design_kind"] == "lumped" else api.fs.DistributedDesign
        design = factory(version=version)
        api_version = api.dll_interface().api_version()
        _native_require(api_version == version, "Loaded FilterSolutions API version differs from the selected installation.")
        _configure(design, spec, api)
        netlist = design.topology.netlist()
        _verify_after_synthesis(design, spec, api)
        if response is None:
            response = _extract_ideal(design, response_spec, api, version)
        result = {"success": True, "engine": ENGINE, "spec": spec,
                  "native": {"aedt_version": version, "api_version": api_version,
                             "pyaedt_version": api.pyaedt_version, "design_kind": spec["design_kind"],
                             "response_source": "nuhertz_lumped_ideal_prototype" if spec["design_kind"] == "distributed" else "nuhertz_lumped_ideal_response",
                             "response_design_kind": "lumped", "response_aedt_version": version,
                             "response_spec": response_spec,
                             "netlist": netlist, "topology": "series_first_lc_ladder" if spec["design_kind"] == "lumped" else "PARALLEL_EDGE_COUPLED",
                             "substrate_type": None if spec["design_kind"] == "lumped" else "MICROSTRIP",
                             "conductor": None if spec["design_kind"] == "lumped" else "COPPER"},
                  "response_ideal": response,
                  "geometry": None, "solver_execution_verified": True, "result_semantics_verified": False,
                  "warnings": ["The response is Nuhertz's ideal filter response, not analysis of the synthesized physical netlist.",
                               "Native synthesis completion does not establish EM convergence, manufacturing feasibility or measured performance.",
                               "HFSS/AEDT export, physical layout and Touchstone phase data are not produced by this route."]}
        if spec["design_kind"] == "distributed":
            result["warnings"].append("The ideal curve comes from a separate native Nuhertz LC ideal prototype with the same filter attributes. It is not a response of the distributed netlist or substrate.")
            result["warnings"].append("Substrate name is a label; the supplied permittivity and loss tangent apply to open microstrip with copper.")
        return validate_native_result(result, spec, version)
    finally:
        if design is not None:
            design.close()
