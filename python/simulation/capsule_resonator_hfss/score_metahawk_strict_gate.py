"""Rank MetaHawk-clone Floquet CSVs against the strict 60 GHz notch gate."""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import math
from pathlib import Path


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _pick_columns(rows: list[dict[str, str]]) -> tuple[str, str] | None:
    if not rows:
        return None
    fields = list(rows[0])
    freq_col = next((name for name in fields if name.lower().startswith("freq")), None)
    if not freq_col:
        return None
    if "trans_from_top1_db" in fields:
        return freq_col, "trans_from_top1_db"
    for expr in (
        "dB(S(FloqPort_bot:1,FloqPort_top:1))",
        "dB(S(Port2,Port1))",
        "dB(S(Port1,Port2))",
    ):
        for field in fields:
            if expr in field:
                return freq_col, field
    return None


def _series(path: Path) -> tuple[list[tuple[float, float]], str] | None:
    rows = _read_rows(path)
    cols = _pick_columns(rows)
    if not cols:
        return None
    freq_col, value_col = cols
    data: list[tuple[float, float]] = []
    for row in rows:
        try:
            data.append((float(row[freq_col]), float(row[value_col])))
        except (KeyError, TypeError, ValueError):
            continue
    if not data:
        return None
    return sorted(data), value_col


def _interp(data: list[tuple[float, float]], freq: float) -> float:
    if freq <= data[0][0]:
        return data[0][1]
    if freq >= data[-1][0]:
        return data[-1][1]
    for (f0, y0), (f1, y1) in zip(data, data[1:]):
        if f0 <= freq <= f1:
            frac = (freq - f0) / (f1 - f0)
            return y0 + frac * (y1 - y0)
    return min(data, key=lambda item: abs(item[0] - freq))[1]


def _bandwidth(data: list[tuple[float, float]], threshold_db: float) -> float:
    freqs = [freq for freq, value in data if value <= threshold_db]
    return max(freqs) - min(freqs) if freqs else 0.0


def score(data: list[tuple[float, float]]) -> dict[str, float | bool]:
    inband = [(freq, value) for freq, value in data if 58.0 <= freq <= 63.5]
    left = [(freq, value) for freq, value in inband if 58.0 <= freq <= 59.5]
    right = [(freq, value) for freq, value in inband if 60.5 <= freq <= 63.5]
    notch_freq, notch_db = min(inband, key=lambda item: item[1])
    s60 = _interp(inband, 60.0)
    left_min = min(value for _, value in left)
    right_min = min(value for _, value in right)
    side_min = min(left_min, right_min)
    pass_gate = s60 <= -10.0 and left_min >= -1.0 and right_min >= -1.0
    penalty = (
        max(0.0, s60 + 10.0) ** 2
        + max(0.0, -1.0 - left_min) ** 2
        + max(0.0, -1.0 - right_min) ** 2
        + 2.0 * abs(notch_freq - 60.0)
    )
    return {
        "score": penalty,
        "pass_gate": pass_gate,
        "notch_freq_ghz": notch_freq,
        "notch_db": notch_db,
        "s60_db": s60,
        "left_min_db": left_min,
        "right_min_db": right_min,
        "side_min_db": side_min,
        "s59p5_db": _interp(inband, 59.5),
        "s60p5_db": _interp(inband, 60.5),
        "bw_below_3db_ghz": _bandwidth(inband, -3.0),
        "bw_below_6db_ghz": _bandwidth(inband, -6.0),
        "bw_below_10db_ghz": _bandwidth(inband, -10.0),
    }


def rank(paths: list[Path]) -> list[dict[str, object]]:
    ranked: list[dict[str, object]] = []
    for path in paths:
        got = _series(path)
        if not got:
            continue
        data, value_col = got
        item = score(data)
        item.update({"file": str(path), "metric_column": value_col})
        ranked.append(item)
    ranked.sort(key=lambda item: (float(item["score"]), abs(float(item["notch_freq_ghz"]) - 60.0)))
    return ranked


def write_outputs(ranked: list[dict[str, object]], output_prefix: Path) -> None:
    yaml_path = output_prefix.with_suffix(".yaml")
    csv_path = output_prefix.with_suffix(".csv")
    data_protocol.require_new([yaml_path, csv_path, output_prefix.with_suffix(".png")])
    data_protocol.write_record(yaml_path, ranked)
    if ranked:
        fields = list(ranked[0])
        with csv_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(ranked)
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    top = ranked[:12]
    if not top:
        return
    labels = [Path(str(item["file"])).stem.replace("metahawk_clone_", "")[:42] for item in top]
    s60 = [float(item["s60_db"]) for item in top]
    side = [float(item["side_min_db"]) for item in top]
    fig, ax = plt.subplots(figsize=(11, 6))
    y = list(range(len(top)))
    ax.barh(y, s60, label="60 GHz", color="#305f9f")
    ax.scatter(side, y, label="worst sideband", color="#d65f2f", zorder=3)
    ax.axvline(-10, color="#305f9f", linestyle="--", linewidth=1)
    ax.axvline(-1, color="#d65f2f", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Transmission metric (dB)")
    ax.set_title("Strict 60 GHz Gate Ranking: need <= -10 dB at 60 and >= -1 dB sidebands")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    with output_prefix.with_suffix(".png").open("xb") as handle:
        fig.savefig(handle, format="png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hfss-dir", type=Path, required=True)
    parser.add_argument("--glob", default="metahawk_clone_*_sparams.csv")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    output_prefix = args.output_prefix
    ranked = rank(sorted(args.hfss_dir.glob(args.glob)))
    write_outputs(ranked, output_prefix)
    print(data_protocol.document({"count": len(ranked), "best": ranked[:5], "output_prefix": str(output_prefix)}), end="")


if __name__ == "__main__":
    main()
