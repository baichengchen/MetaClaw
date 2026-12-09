"""Render the HFSS-vs-analytic cross-solver comparison for the spec-gap pair.

Reads research/figures/spec_gap/hfss_confirmation.yaml (written by
spec_gap_hfss_confirm.py) and produces hfss_vs_analytic.png plus a printed
summary. Run with plain python (numpy/matplotlib).
"""

from __future__ import annotations

import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

from pathlib import Path
import argparse

import numpy as np



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_protocol.require_new([args.output])
    data = data_protocol.read_record(args.input)
    if data.get("status") != "ok":
        print(f"status={data.get('status')}: {data.get('error', 'no detail')}")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150, sharey=True)
    for ax, name, title in zip(axes, ("A", "B"), ("Design A (informative)", "Design B (blind)")):
        d = data["designs"][name]
        nominal = d["raw"]["3.0"]
        freq = np.array(nominal["freq_ghz"])
        s11 = np.array([complex(r, i) for r, i in nominal["s11"]])
        s11_db = 20 * np.log10(np.abs(s11) + 1e-15)
        ax.plot(freq, d["analytic_s11_db"], label="analytic transfer-matrix")
        ax.plot(freq, s11_db, "--", label="HFSS FEM (TEM column)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Frequency (GHz)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("|S11| (dB)")
    fig.suptitle("Cross-solver check: same canonical stack through two independent solvers")
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as handle:
        fig.savefig(handle, format="png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "source_record": str(data_protocol.selected_path(args.input)),
        "evidence_role": "inspection-of-existing-result",
        "hfss_crb_ratio_B_over_A": round(data["hfss_crb_ratio_B_over_A"], 2),
        "analytic_crb_ratio_B_over_A": round(data["analytic_crb_ratio_B_over_A"], 2),
        "crb_sigma_A_hfss": data["designs"]["A"]["crb_sigma_epsr"],
        "crb_sigma_B_hfss": data["designs"]["B"]["crb_sigma_epsr"],
        "runtime_s": data["runtime_s"],
        "figure": str(out),
    }
    for name in ("A", "B"):
        d = data["designs"][name]
        nominal = d["raw"]["3.0"]
        s11 = np.array([complex(r, i) for r, i in nominal["s11"]])
        s11_db = 20 * np.log10(np.abs(s11) + 1e-15)
        summary[f"max_s11_db_discrepancy_{name}"] = round(
            float(np.max(np.abs(s11_db - np.array(d["analytic_s11_db"])))), 3
        )
    print(data_protocol.document(summary))


if __name__ == "__main__":
    main()
