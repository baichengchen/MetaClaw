"""Complex S11 metrics and standalone scientific artifacts, without trace fitting."""
from __future__ import annotations

import cmath
import csv
import math
from pathlib import Path

from . import records
from .contract import POLICY, complex_pairs, frequencies, normalize_s, require


def compare(pngf: dict, hfss: dict) -> dict:
    grid = frequencies(pngf["frequencyHz"])
    other_grid = frequencies(hfss["frequencyHz"])
    require(len(grid) == len(other_grid) and all(abs(a-b) <= POLICY["frequencyToleranceHz"] for a,b in zip(grid, other_grid)), "Frequency samples must match; interpolation is forbidden")
    require(pngf["referenceOhm"] == hfss["referenceOhm"] == 50, "Both S traces must use 50 ohms")
    require(pngf["referencePlane"] == hfss["referencePlane"] == "feed", "Different reference planes")
    left, right = complex_pairs(pngf["s11Complex"]), complex_pairs(hfss["s11Complex"])
    require(len(left) == len(right) == len(grid), "S11 dimensions differ")
    errors = [abs(a-b) for a,b in zip(left,right)]
    rows = []
    for frequency, a, b, error in zip(grid,left,right,errors):
        db_a = 20*math.log10(abs(a)) if abs(a) else None
        db_b = 20*math.log10(abs(b)) if abs(b) else None
        phase = math.degrees(cmath.phase(b/a)) if min(abs(a), abs(b)) >= POLICY["phaseMinimumMagnitude"] else None
        rows.append({"frequencyHz": frequency, "pngfReal": a.real, "pngfImag": a.imag,
                     "hfssReal": b.real, "hfssImag": b.imag, "pngfDb": db_a, "hfssDb": db_b,
                     "complexError": error, "dbDifference": db_b-db_a if db_a is not None and db_b is not None else None,
                     "wrappedPhaseDifferenceDegrees": phase})
    rms = math.sqrt(sum(e*e for e in errors)/len(errors))
    passivity = {"pngf": max(abs(v) for v in left) <= 1 + POLICY["passivityTolerance"],
                 "hfss": max(abs(v) for v in right) <= 1 + POLICY["passivityTolerance"]}
    normalization = {}
    for label, trace, samples in [("pngf",pngf,left),("hfss",hfss,right)]:
        z = complex_pairs(trace["impedanceOhm"])
        require(len(z) == len(samples), "Impedance sample dimensions differ")
        error = max(abs(normalize_s(value)-s) for value,s in zip(z,samples))
        normalization[label] = {"maximumError": error, "accepted": error <= POLICY["normalizationTolerance"]}
    agreement = max(errors) <= POLICY["agreement"]["maximumComplexError"] and rms <= POLICY["agreement"]["rmsComplexError"]
    numerical_screen = agreement and all(passivity.values()) and all(v["accepted"] for v in normalization.values())
    converged = hfss.get("convergenceAccepted") is True
    return {"schema": "metaclaw.pngf-hfss-comparison/2", "policy": POLICY,
            "maximumComplexError": max(errors), "rmsComplexError": rms,
            "passivity": passivity, "normalization": normalization,
            "numericalScreenAccepted": numerical_screen,
            "engineeringAgreementAccepted": numerical_screen and converged,
            "hfssConvergenceAccepted": converged,
            "scientificValidation": False, "measurementValidation": False,
            "rows": rows, "limitations": POLICY["limitations"]}


def write_artifacts(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    records.write(output/"comparison.yaml",report,"comparison")
    with (output/"comparison.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["rows"][0])); writer.writeheader(); writer.writerows(report["rows"])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = report["rows"]
    fig, axes = plt.subplots(2,1,figsize=(9,7),sharex=True,layout="constrained")
    # Separate noncontiguous frequency windows; never draw across unsampled gaps.
    groups, current = [], []
    for row in rows:
        if current and row["frequencyHz"]-current[-1]["frequencyHz"] > 150e6:
            groups.append(current); current=[]
        current.append(row)
    groups.append(current)
    for index, group in enumerate(groups):
        x = [row["frequencyHz"]/1e9 for row in group]
        for key,label,color in [("pngfDb","PNGF","#1463a0"),("hfssDb","HFSS","#c04c22")]:
            axes[0].plot(x,[row[key] for row in group],"o-",label=label if index==0 else None,color=color,markersize=3)
        axes[1].plot(x,[row["complexError"] for row in group],"o-",color="#413469",markersize=3)
    title = "Same planar antenna — 50 Ω feed reference"
    if report.get("freshPngfExecution") is False:
        title += "\nPROVISIONAL: retained PNGF trace"
    if not report["hfssConvergenceAccepted"]:
        title += "\nDIAGNOSTIC: HFSS convergence gate failed"
    axes[0].set(ylabel="S11 (dB)",title=title); axes[0].legend()
    axes[1].axhline(POLICY["agreement"]["maximumComplexError"],color="#777",ls="--",label="Predeclared maximum-error screen")
    axes[1].set(xlabel="Frequency (GHz)",ylabel="|S11 HFSS − S11 PNGF|"); axes[1].legend()
    for axis in axes: axis.grid(alpha=.25)
    fig.savefig(output/"s11-comparison.png",dpi=180); fig.savefig(output/"s11-comparison.pdf"); plt.close(fig)
