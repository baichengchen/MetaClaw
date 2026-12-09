"""Act 1 spec-gap demonstration: S-parameter spec match is not sensing-task success.

Emulates the compiled-spec operating mode of current agentic RF systems
(Atlas RF Studio's Marconi-0 takes a target S-curve; AutoRF's demand compiler
maps requests onto performance primitives like dip frequency/depth), then
shows two capsule-tag designs that are indistinguishable under that spec but
differ by an order of magnitude in fill-permittivity estimation precision —
predicted by the Fisher-information screen and confirmed by Monte-Carlo
maximum-likelihood estimation on the same physics.

Run:  python demo_spec_gap.py            (from python/simulation/)
Outputs: research/figures/spec_gap/*.png and research/spec_gap_demo_results.md
"""

from __future__ import annotations

import itertools
from metaclaw_core import yaml_io
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from capsule_layered_model import capsule_stack
from fim_screen import complex_jacobian, crb_stddev, fisher_information, identifiability_screen

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "research" / "figures" / "spec_gap"
RESULTS_MD = ROOT / "research" / "spec_gap_demo_results.md"

FREQ = np.linspace(55e9, 70e9, 151)
NOISE_VAR = 1e-5          # E|n|^2 per complex S sample  (-50 dB)
FILL_NOMINAL = (3.0, 0.02)  # (eps_r, tan_d) of the capsule fill under test
PRECISION_TARGET = 5e-4     # required 1-sigma on fill eps_r
# (resolves a Delta-eps_r of 1.5e-3 between fill formulations at 3 sigma
#  from a single sweep — the capsule tags' discrimination use case)

ALUMINA = (9.8, 0.0001)
LOSSY_PLA = (8.0, 0.25)   # carbon-loaded printable PLA (lossy at 60 GHz)
AIR = (1.0, 0.0)


# ---------------------------------------------------------------------------
# Compiled-spec emulation (the competitor operating mode)
# ---------------------------------------------------------------------------

def dip_features(s11_db: np.ndarray, freq_hz: np.ndarray) -> Dict[str, float]:
    """Dip frequency and depth of a reflection spectrum, in the compiled-spec
    vocabulary of current agentic RF systems."""
    idx = int(np.argmin(s11_db))
    return {
        "dip_freq_hz": float(freq_hz[idx]),
        "dip_depth_db": float(-s11_db[idx]),
    }


def meets_s_spec(features: Dict[str, float], spec: Dict[str, float]) -> bool:
    """Does a design meet the S-curve spec (dip frequency window + min depth)?"""
    in_band = abs(features["dip_freq_hz"] - spec["dip_freq_hz"]) <= spec["freq_tol_hz"]
    deep_enough = features["dip_depth_db"] >= spec["min_depth_db"]
    return bool(in_band and deep_enough)


# ---------------------------------------------------------------------------
# Forward model plumbing
# ---------------------------------------------------------------------------

def design_spectrum(design: Dict, fill_epsr: float, fill_tand: float) -> np.ndarray:
    s11, s21 = capsule_stack(design, fill_epsr=fill_epsr, fill_tand=fill_tand, freq_hz=FREQ)
    return np.concatenate([s11, s21])


def fill_crb(design: Dict, params: str = "epsr") -> Tuple[np.ndarray, np.ndarray]:
    """(FIM, CRB stddevs) for the fill parameters of a design.

    params = "epsr" (1-parameter) or "epsr+tand" (2-parameter).
    """
    if params == "epsr":
        theta0 = np.array([FILL_NOMINAL[0]])

        def forward(theta):
            return design_spectrum(design, theta[0], FILL_NOMINAL[1])

    elif params == "epsr+tand":
        theta0 = np.array([FILL_NOMINAL[0], FILL_NOMINAL[1]])

        def forward(theta):
            return design_spectrum(design, theta[0], theta[1])

    else:
        raise ValueError(params)

    jac = complex_jacobian(forward, theta0, delta=1e-3)
    fim = fisher_information(jac, noise_var=NOISE_VAR)
    return fim, crb_stddev(fim)


def ml_estimate_fill(
    design: Dict,
    measurement: np.ndarray,
    freq_hz: np.ndarray,
    *,
    fill_tand: float,
    bounds: Tuple[float, float] = (2.0, 4.5),
) -> float:
    """Maximum-likelihood fill_epsr estimate from a noisy [S11;S21] spectrum.

    Coarse grid search (avoids local minima of the resonant response) followed
    by bounded scalar refinement.
    """
    from scipy.optimize import minimize_scalar

    def cost(epsr: float) -> float:
        model = design_spectrum(design, epsr, fill_tand)
        return float(np.sum(np.abs(model - measurement) ** 2))

    grid = np.arange(bounds[0], bounds[1] + 1e-9, 0.05)
    coarse_costs = [cost(e) for e in grid]
    e_best = grid[int(np.argmin(coarse_costs))]
    lo = max(bounds[0], e_best - 0.06)
    hi = min(bounds[1], e_best + 0.06)
    res = minimize_scalar(cost, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-6})
    return float(res.x)


# ---------------------------------------------------------------------------
# Design space (fabbable layers around the fixed capsule geometry)
# ---------------------------------------------------------------------------

def design_space() -> List[Dict]:
    """Grid of tag designs around the fixed skin/shell/fill/shell capsule stack.

    Front side allows a full mirror/gap/mirror arrangement so the space
    contains both fill-interrogating cavities (mirrors around the capsule) and
    front-cavity designs whose dip forms before the wave reaches the fill —
    the physically distinct mechanisms an S-curve spec cannot tell apart.
    0.4 mm alumina is a quarter-wave mirror at 60 GHz.
    """
    slab_options = [None] + [
        (mat_name, mat, t)
        for mat_name, mat in (("AL", ALUMINA), ("LP", LOSSY_PLA))
        for t in (0.3e-3, 0.4e-3, 0.7e-3, 1.0e-3)
    ]
    gaps = [0.0, 0.6e-3, 1.2e-3, 1.8e-3, 2.4e-3]

    def slab_label(option) -> str:
        if option is None:
            return "-"
        name, _, t = option
        return f"{name}{t*1e3:.1f}"

    designs = []
    for fm1, fg, fm2, bg, bm in itertools.product(slab_options, gaps, slab_options, gaps, slab_options):
        front = []
        for opt in (fm1,):
            if opt is not None:
                front.append((opt[1][0], opt[1][1], opt[2]))
        if fg > 0:
            front.append((AIR[0], AIR[1], fg))
        if fm2 is not None:
            front.append((fm2[1][0], fm2[1][1], fm2[2]))
        back = []
        if bg > 0:
            back.append((AIR[0], AIR[1], bg))
        if bm is not None:
            back.append((bm[1][0], bm[1][1], bm[2]))
        designs.append({
            "front_layers": front,
            "back_layers": back,
            "label": (
                f"fm1:{slab_label(fm1)}/fg:{fg*1e3:.1f}/fm2:{slab_label(fm2)}"
                f"/bg:{bg*1e3:.1f}/bm:{slab_label(bm)}"
            ),
        })
    return designs


# ---------------------------------------------------------------------------
# Demonstration driver
# ---------------------------------------------------------------------------

def run_demo(n_trials: int = 400, seed: int = 20260810) -> Dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    spec = {"dip_freq_hz": 60e9, "freq_tol_hz": 1.0e9, "min_depth_db": 10.0}

    designs = design_space()
    passers = []
    for d in designs:
        s11, _ = capsule_stack(d, fill_epsr=FILL_NOMINAL[0], fill_tand=FILL_NOMINAL[1], freq_hz=FREQ)
        s11_db = 20.0 * np.log10(np.abs(s11) + 1e-15)
        feats = dip_features(s11_db, FREQ)
        if meets_s_spec(feats, spec):
            passers.append({"design": d, "features": feats, "s11_db": s11_db})
    if len(passers) < 10:
        spec["min_depth_db"] = 6.0
        passers = []
        for d in designs:
            s11, _ = capsule_stack(d, fill_epsr=FILL_NOMINAL[0], fill_tand=FILL_NOMINAL[1], freq_hz=FREQ)
            s11_db = 20.0 * np.log10(np.abs(s11) + 1e-15)
            feats = dip_features(s11_db, FREQ)
            if meets_s_spec(feats, spec):
                passers.append({"design": d, "features": feats, "s11_db": s11_db})

    for p in passers:
        fim, crb = fill_crb(p["design"], params="epsr")
        p["crb_epsr"] = float(crb[0])
        p["fim"] = fim

    # Matched pairs under the compiled spec: same dip frequency and depth
    # within the tolerances a spec-matching selector uses.
    best_pair = None
    candidates = []
    for a, b in itertools.combinations(passers, 2):
        df = abs(a["features"]["dip_freq_hz"] - b["features"]["dip_freq_hz"])
        dd = abs(a["features"]["dip_depth_db"] - b["features"]["dip_depth_db"])
        if df <= 0.2e9 and dd <= 1.0:
            lo, hi = sorted((a, b), key=lambda p: p["crb_epsr"])
            ratio = hi["crb_epsr"] / lo["crb_epsr"]
            candidates.append((ratio, lo, hi))
    candidates.sort(key=lambda t: t[0], reverse=True)
    strong = [c for c in candidates if c[0] >= 10.0]
    if strong:
        # among order-of-magnitude pairs, prefer the most curve-similar one
        def curve_dist(c):
            return float(np.max(np.abs(c[1]["s11_db"] - c[2]["s11_db"])))
        best_pair = min(strong, key=curve_dist)
    elif candidates:
        best_pair = candidates[0]

    if best_pair is None:
        raise RuntimeError("No spec-matched pair found; widen the design space.")

    ratio, good, bad = best_pair

    # Monte-Carlo ML validation on the matched pair.
    mc = {}
    for name, p in (("good", good), ("bad", bad)):
        clean = design_spectrum(p["design"], FILL_NOMINAL[0], FILL_NOMINAL[1])
        estimates = np.empty(n_trials)
        for t in range(n_trials):
            noise = np.sqrt(NOISE_VAR / 2.0) * (
                rng.standard_normal(clean.size) + 1j * rng.standard_normal(clean.size)
            )
            estimates[t] = ml_estimate_fill(
                p["design"], clean + noise, FREQ, fill_tand=FILL_NOMINAL[1]
            )
        mc[name] = {
            "estimates": estimates,
            "empirical_std": float(np.std(estimates, ddof=1)),
            "bias": float(np.mean(estimates) - FILL_NOMINAL[0]),
        }

    # Two-parameter identifiability screen on both designs.
    screens = {}
    for name, p in (("good", good), ("bad", bad)):
        fim2, crb2 = fill_crb(p["design"], params="epsr+tand")
        screens[name] = {
            "verdict": identifiability_screen(fim2, cond_threshold=1e10),
            "crb2": crb2,
        }

    crbs = np.array([p["crb_epsr"] for p in passers])
    return {
        "spec": spec,
        "n_designs": len(designs),
        "n_passers": len(passers),
        "passer_crb_min": float(crbs.min()),
        "passer_crb_max": float(crbs.max()),
        "passer_crb_spread": float(crbs.max() / crbs.min()),
        "n_matched_pairs": len(candidates),
        "pair": {"good": good, "bad": bad, "crb_ratio": ratio},
        "mc": mc,
        "screens": screens,
        "runtime_s": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _save_figures(result: Dict) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    good, bad = result["pair"]["good"], result["pair"]["bad"]
    freq_ghz = FREQ / 1e9
    paths = []

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(freq_ghz, good["s11_db"], label=f"Design A (informative): {good['design']['label']}")
    ax.plot(freq_ghz, bad["s11_db"], "--", label=f"Design B (blind): {bad['design']['label']}")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|S11| (dB)")
    ax.set_title("Both designs meet the compiled S-spec (dip freq + depth)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    p = FIG_DIR / "s11_overlay.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for name, p_ in (("A (informative)", good), ("B (blind)", bad)):
        def fwd(theta, d=p_["design"]):
            return design_spectrum(d, theta[0], FILL_NOMINAL[1])
        jac = complex_jacobian(fwd, np.array([FILL_NOMINAL[0]]), delta=1e-3)
        sens = np.abs(jac[:, 0])
        n = FREQ.size
        ax.plot(freq_ghz, sens[:n], label=f"{name}: |dS11/d eps|")
        ax.plot(freq_ghz, sens[n:], "--", label=f"{name}: |dS21/d eps|")
    ax.set_yscale("log")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|dS/d eps_fill|")
    ax.set_title("Fill sensitivity: the spectra hid an order-of-magnitude difference")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    p = FIG_DIR / "sensitivity.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    from scipy.stats import norm
    for name, key, color in (("A (informative)", "good", "C0"), ("B (blind)", "bad", "C1")):
        est = result["mc"][key]["estimates"]
        crb = result["pair"][key]["crb_epsr"]
        ax.hist(est, bins=40, density=True, alpha=0.45, color=color,
                label=f"{name}: MC std {result['mc'][key]['empirical_std']:.4f}")
        x = np.linspace(est.min(), est.max(), 400)
        ax.plot(x, norm.pdf(x, loc=FILL_NOMINAL[0] + result["mc"][key]["bias"], scale=crb),
                color=color, lw=2, label=f"{name}: CRB prediction {crb:.4f}")
    ax.axvline(FILL_NOMINAL[0], color="k", lw=1, ls=":")
    ax.set_xlabel("Estimated fill eps_r")
    ax.set_ylabel("Density")
    ax.set_title("Measured-task validation: ML estimator spread vs CRB prediction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    p = FIG_DIR / "mc_histograms.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths.append(p)
    return paths


def _write_results_md(result: Dict, fig_paths: List[Path]) -> None:
    good, bad = result["pair"]["good"], result["pair"]["bad"]
    spec = result["spec"]
    lines = [
        "# Spec-Gap Demonstration Results (analytic layered-media testbed)",
        "",
        f"Generated by `python/simulation/demo_spec_gap.py` (n_trials per design: "
        f"{result['mc']['good']['estimates'].size}, runtime {result['runtime_s']:.0f} s).",
        "",
        "Claim demonstrated: two capsule-tag designs that are equivalent under the",
        "compiled S-parameter spec used by current agentic RF systems differ by an",
        "order of magnitude in fill-permittivity estimation precision — predicted by",
        "the Fisher-information screen and confirmed by Monte-Carlo ML estimation.",
        "",
        "## Setup",
        "",
        f"- Band 55-70 GHz, 151 points; noise E|n|^2 = {NOISE_VAR:.0e} per complex sample (-50 dB).",
        f"- Fill under test: eps_r = {FILL_NOMINAL[0]}, tan_d = {FILL_NOMINAL[1]}; task: estimate eps_r.",
        f"- Compiled S-spec: |S11| dip within {spec['dip_freq_hz']/1e9:.0f} +/- "
        f"{spec['freq_tol_hz']/1e9:.1f} GHz, depth >= {spec['min_depth_db']:.0f} dB.",
        f"- Design space: {result['n_designs']} tag designs (alumina or carbon-loaded-PLA "
        "slabs + air standoffs, both sides of the fixed skin/shell/fill/shell capsule "
        "stack; all layers printable/fabbable).",
        "",
        "## Result",
        "",
        f"- {result['n_passers']} designs meet the S-spec. Across them, task precision "
        f"(CRB sigma on fill eps_r) spans {result['passer_crb_min']:.5f} to "
        f"{result['passer_crb_max']:.5f} — a {result['passer_crb_spread']:.0f}x spread. "
        "The compiled spec leaves the sensing task almost unconstrained: a selector "
        "optimizing to the S-curve can return any of these, including near-blind designs.",
        f"- {result['n_matched_pairs']} pairs are spec-matched even more tightly "
        "(dip freq within 0.2 GHz, depth within 1 dB) — indistinguishable to an "
        "S-curve-matching selector.",
        f"- Selected matched pair: A = `{good['design']['label']}`, B = `{bad['design']['label']}`.",
        f"  - A: dip {good['features']['dip_freq_hz']/1e9:.2f} GHz / "
        f"{good['features']['dip_depth_db']:.1f} dB, CRB sigma(eps_r) = {good['crb_epsr']:.4f}",
        f"  - B: dip {bad['features']['dip_freq_hz']/1e9:.2f} GHz / "
        f"{bad['features']['dip_depth_db']:.1f} dB, CRB sigma(eps_r) = {bad['crb_epsr']:.4f}",
        f"  - Predicted precision ratio: {result['pair']['crb_ratio']:.1f}x",
        "",
        "Monte-Carlo ML validation (same physics, same noise):",
        "",
        f"- A empirical std {result['mc']['good']['empirical_std']:.4f} "
        f"(CRB {good['crb_epsr']:.4f}), bias {result['mc']['good']['bias']:+.4f}",
        f"- B empirical std {result['mc']['bad']['empirical_std']:.4f} "
        f"(CRB {bad['crb_epsr']:.4f}), bias {result['mc']['bad']['bias']:+.4f}",
        f"- Precision target sigma <= {PRECISION_TARGET} (resolve Delta eps_r = "
        f"{3 * PRECISION_TARGET:.1e} between fill formulations at 3 sigma): "
        f"A {'PASSES' if result['mc']['good']['empirical_std'] <= PRECISION_TARGET else 'FAILS'} "
        f"({PRECISION_TARGET / result['mc']['good']['empirical_std']:.1f}x margin), "
        f"B {'PASSES' if result['mc']['bad']['empirical_std'] <= PRECISION_TARGET else 'FAILS'} "
        f"({result['mc']['bad']['empirical_std'] / PRECISION_TARGET:.1f}x short). "
        f"Equivalently, B needs {result['pair']['crb_ratio']**2:.0f}x more averaging time "
        "to match A's single-sweep precision (variance scales as 1/N).",
        "",
        "Two-parameter (eps_r, tan_d) identifiability screen:",
        "",
    ]
    for name, key in (("A", "good"), ("B", "bad")):
        v = result["screens"][key]["verdict"]
        crb2 = result["screens"][key]["crb2"]
        lines.append(
            f"- {name}: identifiable={v.identifiable}, rank={v.rank}, "
            f"cond={v.condition_number:.2e}, CRB sigma(eps_r)={crb2[0]:.4f}, "
            f"sigma(tan_d)={crb2[1]:.5f}"
        )
    lines += [
        "",
        "## Figures",
        "",
    ]
    for p in fig_paths:
        rel = p.relative_to(ROOT)
        lines.append(f"![{p.stem}]({rel.as_posix().replace('research/', '')})")
    lines += [
        "",
        "## Scope",
        "",
        "This is the computational core of Act 1 on an analytic layered-media testbed",
        "(exact Maxwell solutions for planar stacks; the physical tags' PEC resonator",
        "walls are outside a 1D model). The compiled-spec selector emulates the spec",
        "format of Atlas RF Studio (target S-curve input) and AutoRF (performance",
        "primitives); running AutoRF itself and fabricating/measuring the matched pair",
        "are the full-paper steps. Full-wave confirmation on the HFSS capsule designs",
        "is reported separately when solver access is available.",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    result = run_demo()
    fig_paths = _save_figures(result)
    _write_results_md(result, fig_paths)
    print(yaml_io.dumps({
        "n_designs": result["n_designs"],
        "n_passers": result["n_passers"],
        "passer_crb_spread": round(result["passer_crb_spread"], 1),
        "n_matched_pairs": result["n_matched_pairs"],
        "design_A": result["pair"]["good"]["design"]["label"],
        "design_B": result["pair"]["bad"]["design"]["label"],
        "crb_A": result["pair"]["good"]["crb_epsr"],
        "crb_B": result["pair"]["bad"]["crb_epsr"],
        "crb_ratio": result["pair"]["crb_ratio"],
        "mc_std_A": result["mc"]["good"]["empirical_std"],
        "mc_std_B": result["mc"]["bad"]["empirical_std"],
        "runtime_s": round(result["runtime_s"], 1),
    }))
    print(f"figures: {[str(p) for p in fig_paths]}")
    print(f"results: {RESULTS_MD}")


if __name__ == "__main__":
    main()
