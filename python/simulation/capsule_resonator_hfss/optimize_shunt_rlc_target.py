"""Optimize a frequency-specific shunt resonator target for the 60 GHz sensor.

This is not a replacement for HFSS.  It is a fast network-model target used to
avoid another round of "flat absorber" geometry.  The target branch is a
series RLC resonator shunted across a 50 ohm through path:

    Z_branch = R + j*w*L + 1/(j*w*C)
    C = 1 / ((2*pi*60 GHz)^2 * L)

For a good physical resonator candidate, the printable 3D geometry must realize
approximately this branch impedance: low R at 60 GHz and high reactance within
a few GHz away from resonance.
"""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any



Z0 = 50.0
F0_HZ = 60e9


@dataclass(frozen=True)
class RlcTarget:
    name: str
    resistance_ohm: float
    q_unloaded: float

    @property
    def inductance_h(self) -> float:
        return self.q_unloaded * self.resistance_ohm / (2 * math.pi * F0_HZ)

    @property
    def capacitance_f(self) -> float:
        return 1.0 / ((2 * math.pi * F0_HZ) ** 2 * self.inductance_h)

    @property
    def inductance_nh(self) -> float:
        return self.inductance_h * 1e9

    @property
    def capacitance_ff(self) -> float:
        return self.capacitance_f * 1e15


def branch_impedance(target: RlcTarget, freq_ghz: float) -> complex:
    w = 2 * math.pi * freq_ghz * 1e9
    return target.resistance_ohm + 1j * w * target.inductance_h + 1.0 / (1j * w * target.capacitance_f)


def shunt_sparams(target: RlcTarget, freq_ghz: float) -> tuple[complex, complex]:
    y = 1.0 / branch_impedance(target, freq_ghz)
    s21 = 2.0 / (2.0 + Z0 * y)
    s11 = -(Z0 * y) / (2.0 + Z0 * y)
    return s21, s11


def db(value: complex) -> float:
    return 20 * math.log10(max(abs(value), 1e-15))


def score(freqs: list[float], s21_db: list[float]) -> dict[str, Any]:
    win = [i for i, f in enumerate(freqs) if abs(f - 60.0) <= 0.5]
    notch = min(win, key=lambda i: s21_db[i])
    side = [i for i, f in enumerate(freqs) if 55.0 <= f <= 58.0 or 62.0 <= f <= 70.0]
    threshold = s21_db[notch] + 3.0
    lo = notch
    while lo > 0 and s21_db[lo - 1] <= threshold:
        lo -= 1
    hi = notch
    while hi < len(freqs) - 1 and s21_db[hi + 1] <= threshold:
        hi += 1
    bandwidth = freqs[hi] - freqs[lo] if hi > lo else None
    side_values = [s21_db[i] for i in side]
    side_median = sorted(side_values)[len(side_values) // 2]
    side_worst = min(side_values)
    side_best = max(side_values)
    return {
        "notch_freq_ghz": freqs[notch],
        "notch_s21_db": s21_db[notch],
        "notch_3db_bandwidth_ghz": bandwidth,
        "notch_q_from_3db": freqs[notch] / bandwidth if bandwidth else None,
        "sideband_best_s21_db": side_best,
        "sideband_worst_s21_db": side_worst,
        "sideband_median_s21_db": side_median,
        "notch_depth_vs_sideband_median_db": side_median - s21_db[notch],
        "passes": (
            abs(freqs[notch] - 60.0) <= 0.25
            and s21_db[notch] <= -15.0
            and side_median >= -2.0
            and side_worst >= -5.0
            and bandwidth is not None
            and bandwidth <= 1.5
        ),
    }


def physical_hint(target: RlcTarget) -> dict[str, float | str]:
    # Wheeler estimate candidates for a printable helical inductor.  This is a
    # first-cut geometry hint only; the HFSS shunt model must validate it.
    candidates: list[tuple[float, dict[str, float]]] = []
    for radius in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        for turns in (1.0, 1.25, 1.45, 1.60, 1.80):
            for height in (0.8, 1.0, 1.2, 1.4):
                pitch_clearance = height / turns - 0.50
                if pitch_clearance < 0.15:
                    continue
                r_in = radius / 25.4
                l_in = height / 25.4
                l_nh = 1e3 * (r_in * r_in * turns * turns / (9 * r_in + 10 * l_in))
                candidates.append(
                    (
                        abs(l_nh - target.inductance_nh),
                        {
                            "helix_radius_mm": radius,
                            "turns": turns,
                            "height_mm": height,
                            "estimated_l_nh": l_nh,
                            "pitch_clearance_mm": pitch_clearance,
                            "outer_diameter_mm": 2 * radius + 0.50,
                        },
                    )
                )
    best = sorted(candidates, key=lambda item: item[0])[0][1]
    eps0 = 8.8541878128e-12
    epsr = 2.57
    gap_m = 0.45e-3
    area_m2 = target.capacitance_f * gap_m / (eps0 * epsr)
    best.update(
        {
            "target_plate_area_mm2_no_fringe": area_m2 * 1e6,
            "target_square_plate_side_mm_no_fringe": math.sqrt(area_m2) * 1e3,
            "minimum_printable_plate_side_mm": 0.50,
            "note": "Use this only as a geometry seed. The HFSS shunt model is the authority.",
        }
    )
    return best


def evaluate(target: RlcTarget, output_dir: Path) -> dict[str, Any]:
    freqs = [55.0 + 0.025 * i for i in range(int(round((70.0 - 55.0) / 0.025)) + 1)]
    rows = []
    s21_db = []
    for freq in freqs:
        z = branch_impedance(target, freq)
        s21, s11 = shunt_sparams(target, freq)
        row = [freq, db(s21), db(s11), z.real, z.imag, abs(z)]
        rows.append(row)
        s21_db.append(row[1])
    metrics = score(freqs, s21_db)
    metrics.update(
        {
            "target": {
                **asdict(target),
                "inductance_nh": target.inductance_nh,
                "capacitance_ff": target.capacitance_ff,
            },
            "physical_seed": physical_hint(target),
        }
    )
    csv_path = output_dir / f"{target.name}_equivalent_sparams.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Frequency_GHz", "dB(S21)", "dB(S11)", "Zbranch_R_ohm", "Zbranch_X_ohm", "abs_Zbranch_ohm"])
        writer.writerows(rows)
    metrics["csv"] = str(csv_path)
    data_protocol.write_record(output_dir / f"{target.name}_equivalent_metrics.yaml", metrics)
    return metrics


def plot(output_dir: Path, metrics: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[plot] matplotlib unavailable: {exc}")
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for item in metrics:
        freqs, s21 = [], []
        with Path(item["csv"]).open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                freqs.append(float(row["Frequency_GHz"]))
                s21.append(float(row["dB(S21)"]))
        ax.plot(freqs, s21, label=item["target"]["name"])
    ax.axvline(60.0, color="black", lw=0.8, ls=":")
    ax.axhline(-15.0, color="black", lw=0.8, ls="--", alpha=0.4)
    ax.axhspan(-2.0, 0.5, color="green", alpha=0.05)
    ax.set_xlim(55, 70)
    ax.set_ylim(-35, 1)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("S21 (dB)")
    ax.set_title("Equivalent high-Q shunt resonator targets")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    path = output_dir / "shunt_rlc_target_optimization.png"
    data_protocol.save_figure(fig, path, dpi=180)
    print(f"[plot] wrote {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    for resistance in (1.0, 2.0, 3.0, 5.0):
        for q in (100.0, 150.0, 200.0, 300.0, 400.0):
            name = f"target_R{int(resistance * 10):02d}_Q{int(q):03d}"
            candidates.append(RlcTarget(name=name, resistance_ohm=resistance, q_unloaded=q))
    metrics = [evaluate(target, output_dir) for target in candidates]
    plot(output_dir, metrics)
    best = sorted(
        metrics,
        key=lambda item: (
            not item["passes"],
            abs(item["notch_freq_ghz"] - 60.0),
            -item["notch_depth_vs_sideband_median_db"],
            item["notch_3db_bandwidth_ghz"] or 999,
        ),
    )[0]
    summary = {"best": best, "all": metrics}
    path = output_dir / "shunt_rlc_target_optimization_summary.yaml"
    data_protocol.write_record(path, summary)
    print(data_protocol.document({"best": best}))


if __name__ == "__main__":
    main()
