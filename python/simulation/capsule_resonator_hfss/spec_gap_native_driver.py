"""Driver for the native AEDT spec-gap confirmation.

Launches ansysedt.exe -ng -runscriptandexit spec_gap_native.py, parses the
exported Touchstone files, computes per-design Fisher information, compares
against the analytic transfer-matrix model, and writes
research/figures/spec_gap/hfss_confirmation.yaml (same schema as the PyAEDT
path, consumed by spec_gap_hfss_figures.py and the demo page assembler).

Run with plain python (numpy required, no PyAEDT needed).
"""

from __future__ import annotations

import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import os
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM_DIR = HERE.parent
sys.path.insert(0, str(SIM_DIR))

from capsule_layered_model import Layer, stack_sparams  # noqa: E402
from fim_screen import fisher_information  # noqa: E402

ROOT = SIM_DIR.parents[1]
OUT_YAML = None
WORK = None
ANSYSEDT = None

NOISE_VAR = 1e-5
FILL_TAND = 0.02
FILLS = ("2.9", "3.0", "3.1")

AL = (9.8, 0.0001)
LP = (8.0, 0.25)
SKIN = (2.57, 0.015, 0.2e-3)
SHELL = (3.0, 0.05, 0.1e-3)
FILL_T = 2.0e-3
AIR_PAD = 1.5e-3


def design_layers(name: str, fill_epsr: float):
    front = {
        "A": [(AL[0], AL[1], 0.3e-3), (AL[0], AL[1], 0.7e-3)],
        "B": [(LP[0], LP[1], 1.0e-3), (1.0, 0.0, 0.6e-3), (LP[0], LP[1], 0.3e-3)],
    }[name]
    back = {
        "A": [(1.0, 0.0, 1.2e-3), (LP[0], LP[1], 0.4e-3)],
        "B": [(LP[0], LP[1], 1.0e-3)],
    }[name]
    # Include the air pads so complex S-parameters share the HFSS reference planes.
    return (
        [(1.0, 0.0, AIR_PAD)]
        + list(front)
        + [SKIN, SHELL, (fill_epsr, FILL_TAND, FILL_T), SHELL]
        + list(back)
        + [(1.0, 0.0, AIR_PAD)]
    )


def analytic_reference(name: str, freq_hz: np.ndarray, fill_epsr: float):
    layers = [Layer(*spec) for spec in design_layers(name, fill_epsr)]
    return stack_sparams(layers, freq_hz)


def parse_touchstone_2port(path: Path):
    """Return (freq_hz, s11, s21) complex arrays from a .s2p file."""
    unit_scale = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
    scale = 1e9
    fmt = "MA"
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("!"):
            continue
        if line.startswith("#"):
            tokens = line[1:].upper().split()
            for tok in tokens:
                if tok in unit_scale:
                    scale = unit_scale[tok]
                if tok in ("MA", "RI", "DB"):
                    fmt = tok
            continue
        parts = [float(x) for x in line.split()]
        if len(parts) >= 9:
            rows.append(parts[:9])
    data = np.array(rows)
    freq = data[:, 0] * scale

    def pair(col):
        a, b = data[:, col], data[:, col + 1]
        if fmt == "RI":
            return a + 1j * b
        if fmt == "DB":
            mag = 10 ** (a / 20.0)
            return mag * np.exp(1j * np.deg2rad(b))
        return a * np.exp(1j * np.deg2rad(b))

    # 2-port touchstone column order: S11 S21 S12 S22
    return freq, pair(1), pair(3)


def main() -> None:
    global OUT_YAML, WORK, ANSYSEDT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--ansysedt", type=Path, required=True)
    args = parser.parse_args()
    OUT_YAML, WORK, ANSYSEDT = args.output.resolve(), args.work_dir.resolve(), args.ansysedt.resolve()
    data_protocol.require_new([OUT_YAML, WORK])
    if OUT_YAML.suffix != ".yaml":
        raise ValueError("Confirmation output requires .yaml")
    t0 = time.time()
    out = {"status": "failed", "designs": {}, "started_unix": int(t0), "backend": "native_ansysedt"}
    OUT_YAML.parent.mkdir(parents=True, exist_ok=True)
    try:
        WORK.mkdir(parents=True, exist_ok=False)
        done_marker = WORK / "native_done.yaml"
        stage_module = runpy.run_path(str(HERE / "native_stage.py"))
        stage = stage_module["stage_native"](HERE / "spec_gap_native.py", WORK / "native-stage")

        env = os.environ.copy()
        env["METACLAW_SPECGAP_OUTDIR"] = str(WORK)
        env["METACLAW_SPECGAP_LOG"] = str(WORK / "native.log")
        command = [str(ANSYSEDT), "-ng", "-runscriptandexit",
                   stage["staged_script"]]
        print("[driver] launching:", " ".join(command))
        subprocess.run(command, cwd=str(ROOT), env=env, check=True, timeout=5400)

        # ansysedt may return before file writes settle.
        deadline = time.time() + 120
        while time.time() < deadline and not done_marker.exists():
            time.sleep(2)
        done = data_protocol.read_native_record(done_marker, stage["execution_id"])
        if done.get("status") != "ok":
            raise RuntimeError(f"native script status: {done.get('status')}")

        out["native_execution_id"] = stage["execution_id"]
        for name in ("A", "B"):
            raw = {}
            for fill in FILLS:
                s2p = WORK / f"specgap_{name}_fill{fill.replace('.', 'p')}.s2p"
                freq, s11, s21 = parse_touchstone_2port(s2p)
                raw[fill] = {
                    "freq_ghz": (freq / 1e9).tolist(),
                    "s11": [[float(v.real), float(v.imag)] for v in s11],
                    "s21": [[float(v.real), float(v.imag)] for v in s21],
                }
            lo, hi = raw[FILLS[0]], raw[FILLS[2]]
            delta = float(FILLS[2]) - float(FILLS[0])

            def spectrum(entry):
                s11 = np.array([complex(r, i) for r, i in entry["s11"]])
                s21 = np.array([complex(r, i) for r, i in entry["s21"]])
                return np.concatenate([s11, s21])

            jac = ((spectrum(hi) - spectrum(lo)) / delta).reshape(-1, 1)
            fim = float(fisher_information(jac, noise_var=NOISE_VAR)[0, 0])

            freq_hz = np.array(raw["3.0"]["freq_ghz"]) * 1e9
            sa_lo = np.concatenate(analytic_reference(name, freq_hz, float(FILLS[0])))
            sa_hi = np.concatenate(analytic_reference(name, freq_hz, float(FILLS[2])))
            jac_a = ((sa_hi - sa_lo) / delta).reshape(-1, 1)
            fim_a = float(fisher_information(jac_a, noise_var=NOISE_VAR)[0, 0])
            s11_a, _ = analytic_reference(name, freq_hz, 3.0)

            out["designs"][name] = {
                "raw": raw,
                "fim_epsr": fim,
                "crb_sigma_epsr": float(1.0 / np.sqrt(fim)),
                "analytic_fim_epsr": fim_a,
                "analytic_s11_db": (20 * np.log10(np.abs(s11_a) + 1e-15)).tolist(),
            }

        fim_a = out["designs"]["A"]["fim_epsr"]
        fim_b = out["designs"]["B"]["fim_epsr"]
        out["hfss_crb_ratio_B_over_A"] = float(np.sqrt(fim_a / fim_b))
        out["analytic_crb_ratio_B_over_A"] = float(np.sqrt(
            out["designs"]["A"]["analytic_fim_epsr"] / out["designs"]["B"]["analytic_fim_epsr"]
        ))
        out["status"] = "ok"
    except Exception as exc:
        import traceback
        out["status"] = "error"
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-4000:]
    out["runtime_s"] = round(time.time() - t0, 1)
    data_protocol.write_record(OUT_YAML, out)
    print(data_protocol.document({k: v for k, v in out.items() if k != "designs"}))


if __name__ == "__main__":
    main()
