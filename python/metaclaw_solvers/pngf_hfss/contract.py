"""Fixed comparison policy and fail-closed input/complex-data contracts."""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any


# Declared before observing the first HFSS result. These are engineering screening
# thresholds, not a measurement-validation or mesh-independence claim.
POLICY = {
    "id": "pngf-hfss-planar-direct-v1",
    "adaptive": {"MaxDeltaS": 0.01, "MaximumPasses": 15, "MinimumPasses": 2,
                 "MinimumConvergedPasses": 2, "PercentRefinement": 30, "BasisOrder": 1},
    "resources": {"cores": 4, "tasks": 1, "gpus": 0, "use_auto_settings": False},
    "agreement": {"maximumComplexError": 0.05, "rmsComplexError": 0.03},
    "passivityTolerance": 1e-5,
    "normalizationTolerance": 1e-7,
    "frequencyToleranceHz": 1.0,
    "phaseMinimumMagnitude": 1e-6,
    "referenceOhm": 50.0,
    "phasorConvention": "exp(+j omega t); raw S, no conjugation or fitted phase shift",
    "referencePlane": "feed; source-side network is identity (direct matching, coax disabled)",
    "limitations": [
        "Planar unrolled PEC sheet and dielectric board; displayed glasses CAD is not simulated.",
        "HFSS continuous finite lumped sheet approximates PNGF discrete impressed-current edges.",
        "HFSS radiation boundary differs from PNGF PML; no boundary-distance independence study.",
        "HFSS adapts at the highest selected frequency; convergence at other samples is not independently established.",
        "No PNGF grid-refinement or HFSS independent mesh-refinement study in this comparison.",
        "Agreement thresholds are engineering screening criteria, not measurement validation.",
    ],
}


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def number(value: Any) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), "Expected a real number")
    require(math.isfinite(value), "Nonfinite physical value")
    return float(value)


def complex_pairs(values: Any) -> list[complex]:
    require(isinstance(values, list) and values, "Complex samples must be a nonempty list")
    result = []
    for pair in values:
        require(isinstance(pair, list) and len(pair) == 2, "Expected [real, imaginary] pair")
        result.append(complex(number(pair[0]), number(pair[1])))
    return result


def frequencies(values: Any) -> list[float]:
    require(isinstance(values, list) and len(values) >= 2, "At least two frequencies required")
    result = [number(value) for value in values]
    require(all(value > 0 for value in result) and result == sorted(set(result)), "Frequency grid must be positive, sorted and unique")
    return result


def normalize_s(z: complex, reference: float = 50.0) -> complex:
    require(abs(z + reference) > 1e-12, "Singular impedance normalization")
    return (z - reference) / (z + reference)


def validate_input(model: dict, candidate: dict, job: dict) -> dict:
    """Check source ownership and RF scope; geometry admission belongs to the export model producer."""
    require(model.get("schema") == "metahz.antenna.hfss-export-model/1", "Wrong export model schema")
    require(model.get("state") == "unsolved_comparison_input" and model.get("units") == "mm", "Wrong export state/units")
    require(job.get("status") == "complete", "Comparison requires a completed job")
    require(model["source"]["jobId"] == job["jobId"] and candidate["inputBindingSha256"] == job["inputBindingSha256"], "Different source job")
    require(0 <= model["source"]["revision"] <= job["revision"], "Invalid source revision")
    require(model["source"]["candidateId"] == candidate["candidateId"], "Different source candidate")
    definition = candidate["inputs"]["definition"]
    native = definition["native"]
    require(definition["placement"]["mapping"] == "unrolled", "Only planar unrolled input is supported")
    require(not native["covers"]["enabled"] and not native["shield"]["enabled"], "Covers/shield not supported")
    require(native["mesh"]["faces_per_tile"] == 1, "One-face PEC grid required")
    require(definition["topology"]["mode"] == "connected" and candidate["topology"]["valid"] is True, "Connected admitted topology required")
    networks = definition["networks"]
    require(len(networks) == 1 and networks[0]["matching"]["topology"] == "direct" and not networks[0]["coax"]["enabled"], "Network must be direct with coax disabled")
    require(len(native["ports"]) == 1 and model["port"]["referenceOhm"] == 50 and model["port"]["model"] == "finite_lumped_sheet_approximation", "Expected one finite 50-ohm lumped port")
    rf = candidate["rf"]
    grid = frequencies(model["frequenciesHz"])
    require(grid == frequencies(rf["frequencyHz"]), "Selected frequency grid differs from PNGF result")
    request=job["request"]
    requested=native["frequencies_hz"]
    if request.get("frequency_samples_hz") is not None:
        require(request.get("frequency_window_hz") is None, "Mixed frequency selectors")
        requested=request["frequency_samples_hz"]
    elif request.get("frequency_window_hz") is not None:
        windows=request["frequency_window_hz"]
        if not isinstance(windows[0],list): windows=[windows]
        requested=[hz for hz in requested if any(low<=hz<=high for low,high in windows)]
    require(grid==requested and all(hz in native["frequencies_hz"] for hz in grid), "Selected frequency grid differs from completed request")
    evidence=candidate["evidence"]
    require(evidence["solver"].startswith("PNGF ") and evidence["algebraicallyConverged"] is True and evidence["freshCpuParity"]["passed"] is True, "Admitted native PNGF numerical evidence required")
    residuals=[number(value) for value in rf["equationResidual"]]
    require(len(residuals)==len(grid) and all(0<=value<=number(evidence["residualTolerance"]) for value in residuals), "PNGF equation residual outside recorded tolerance")
    require(rf["portReferenceImpedanceOhm"] == [50] and rf["feedReferenceImpedanceOhm"] == 50, "Reference impedance differs")
    require(rf["referencePlane"] == "source side of declared coax and matching network", "Unknown PNGF reference plane")
    samples = complex_pairs([matrix[0][0] for matrix in rf["sParametersComplex"]])
    require(all(len(matrix) == 1 and len(matrix[0]) == 1 for matrix in rf["sParametersComplex"]), "One-port samples required")
    impedances = complex_pairs([matrix[0][0] for matrix in rf["impedanceMatrixOhm"]])
    antenna_impedances = complex_pairs([matrix[0][0] for matrix in rf["antennaImpedanceMatrixOhm"]])
    require(len(grid) == len(samples) == len(impedances) == len(antenna_impedances), "PNGF sample dimensions differ")
    norm_error = max(abs(normalize_s(z) - s) for z, s in zip(impedances, samples))
    require(norm_error <= POLICY["normalizationTolerance"], "PNGF S/Z normalization mismatch")
    require(max(abs(z - a) for z, a in zip(impedances, antenna_impedances)) <= POLICY["normalizationTolerance"], "Direct network is not identity")
    validate_geometry(model, candidate)
    return {"schema": "metaclaw.pngf-hfss-input/1", "source": deepcopy(model["source"]),
            "frequenciesHz": grid, "referenceOhm": 50, "policy": deepcopy(POLICY),
            "pngfNormalizationError": norm_error,
            "pngfPassivityAccepted": max(abs(s) for s in samples) <= 1 + POLICY["passivityTolerance"],
            "geometryAdmission": "existing completed-candidate HFSS export model; native readback required",
            "independentDiscretizationValidation": False, "measurementValidation": False}


def validate_geometry(model: dict, candidate: dict) -> None:
    """Independently compare exported rectangle coverage with native enabled tiles."""
    native = candidate["inputs"]["definition"]["native"]
    board, mesh = native["board"], native["mesh"]
    length, width, thickness = [board[key] for key in ("length_mm", "width_mm", "thickness_mm")]
    require(model["board"]["sizeMm"] == [length,width,thickness] and model["board"]["originMm"] == [-length/2,-width/2,-thickness/2], "Exported board differs")
    material = model["board"]["material"]
    require(material["relativePermittivity"] == native["dielectric"]["relative_permittivity"] and material["lossTangent"] == native["dielectric"]["loss_tangent"], "Exported dielectric differs")
    dx,dy = length/mesh["cells_x"], width/mesh["cells_y"]
    net_by_id = {tile_id: component["net"] for component in candidate["topology"]["components"] for tile_id in component["tileIds"]}
    expected = {tile["id"]: net_by_id[tile["id"]] for tile in candidate["geometry"]["tiles"] if tile["enabled"]}
    covered = {}
    def cell(value):
        require(abs(value-round(value)) <= 1e-8, "Copper edge is not on PNGF tile grid")
        return round(value)
    require(model["copper"]["model"] == "zero_thickness_pec" and model["copper"]["zMm"] == thickness/2, "Wrong copper model/plane")
    for rectangle in model["copper"]["rectangles"]:
        x,y,z = rectangle["originMm"]; sx,sy = rectangle["sizeMm"]
        require(z == thickness/2 and sx > 0 and sy > 0, "Invalid PEC rectangle")
        x0,y0,nx,ny = cell((x+length/2)/dx),cell((y+width/2)/dy),cell(sx/dx),cell(sy/dy)
        for row in range(y0,y0+ny):
            for column in range(x0,x0+nx):
                key = f"{row}:{column}"
                require(key not in covered, "Exported copper rectangles overlap")
                covered[key] = rectangle["net"]
    require(covered == expected, "Exported copper differs from selected candidate tiles/nets")
    port = native["ports"][0]; axis = port["axis"]
    require(axis in ("x","y") and port["polarity"] in (-1,1), "Invalid native port")
    cx = (port["x_cell"] + (port["series_cells"] if axis=="x" else port["parallel_cells"]-1)/2)*dx-length/2
    cy = (port["y_cell"] + (port["series_cells"] if axis=="y" else port["parallel_cells"]-1)/2)*dy-width/2
    sx = (port["series_cells"] if axis=="x" else port["parallel_cells"])*dx
    sy = (port["series_cells"] if axis=="y" else port["parallel_cells"])*dy
    def vector_close(actual, wanted):
        require(len(actual)==len(wanted) and all(abs(a-b)<=1e-10 for a,b in zip(actual,wanted)), "Exported port geometry differs")
    vector_close(model["port"]["originMm"],[cx-sx/2,cy-sy/2,thickness/2]); vector_close(model["port"]["sizeMm"],[sx,sy])
    half = (sx if axis=="x" else sy)/2
    for key,sign in (("start",-1),("end",1)):
        offset = sign*port["polarity"]*half
        vector_close(model["port"]["integrationLineMm"][key],[cx+(offset if axis=="x" else 0),cy+(offset if axis=="y" else 0),thickness/2])
