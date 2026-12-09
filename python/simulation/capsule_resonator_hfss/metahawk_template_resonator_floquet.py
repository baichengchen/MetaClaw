"""Build 60 GHz resonator Floquet models by cloning MetaHawk's v4 template.

This intentionally uses ``MetaHawk/HFSS/amc_floquet_v4.aedt`` as the starting
point.  The script preserves the template's AirBox, lattice pairs, dual 2-mode
Floquet ports, scan variables, and source convention.  Only the internal
AMC objects are removed and replaced with capsule-sensing resonator geometry.

Outputs are saved into MetaGrasp/HFSS as one AEDT per resonator family so the
template settings are not reconstructed by hand for each design.
"""

from __future__ import annotations

import argparse
import csv
import runpy
from types import SimpleNamespace as _ProtocolNamespace
from pathlib import Path as _ProtocolPath

data_protocol = _ProtocolNamespace(**runpy.run_path(str(_ProtocolPath(__file__).with_name("data_protocol.py"))))

import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]

from ansys.aedt.core import Hfss


SOURCE_TEMPLATE = None

TEMPLATE_DESIGN = "amc_chessboard_paper"
HFSS_VERSION = "2024.2"

SUPER_MM = 3.96
HALF_MM = SUPER_MM / 2.0
SUPPORT_T_MM = 0.20
CONDUCTOR_T_MM = 0.20
F_START_GHZ = 58.0
F_STOP_GHZ = 63.5
F_POINTS = 111

BAMBU_PLA_EPSR = 2.57
BAMBU_PLA_TAND = 0.015


def mm(value: float) -> str:
    return f"{value:.6f}mm"


@dataclass(frozen=True)
class ResonatorSpec:
    name: str
    family: str
    note: str
    outer_x_mm: float | None = None
    outer_y_mm: float | None = None
    outer_z_mm: float | None = None
    length_mm: float | None = None
    length2_mm: float | None = None
    separation_mm: float | None = None
    cap_len_mm: float | None = None
    top_scale: float = 1.0
    top_x_offset_mm: float = 0.0
    top_y_offset_mm: float = 0.0
    gap2_mm: float | None = None
    width_mm: float = 0.50
    gap_mm: float = 0.50
    support_t_mm: float = SUPPORT_T_MM
    conductor_t_mm: float = CONDUCTOR_T_MM
    helix_radius_mm: float | None = None
    helix_turns: float | None = None
    helix_height_mm: float | None = None
    cap_size_mm: float = 0.50
    coupler_len_mm: float = 0.60
    coupler_gap_mm: float = 0.60
    carrier_xy_mm: float = 3.50
    carrier_wall_mm: float = 0.50


SPECS = {
    "srr": ResonatorSpec(
        name="metahawk_clone_srr_y2265_x170_w050_g050",
        family="srr",
        outer_x_mm=2.265,
        outer_y_mm=1.70,
        width_mm=0.50,
        gap_mm=0.50,
        note="Printable rectangular SRR inserted into exact MetaHawk dual-Floquet template.",
    ),
    "srr_x2308_y1732_g050": ResonatorSpec(
        name="metahawk_clone_srr_x2308_y1732_w050_g050",
        family="srr",
        outer_x_mm=2.308,
        outer_y_mm=1.732,
        width_mm=0.50,
        gap_mm=0.50,
        note="SRR scaled from the 61.65 GHz top-mode-1 notch toward about 60.5 GHz.",
    ),
    "srr_x2327_y1747_g050": ResonatorSpec(
        name="metahawk_clone_srr_x2327_y1747_w050_g050",
        family="srr",
        outer_x_mm=2.327,
        outer_y_mm=1.747,
        width_mm=0.50,
        gap_mm=0.50,
        note="SRR scaled by 61.65/60 from the MetaHawk-clone notch to target 60 GHz.",
    ),
    "srr_x2347_y1761_g050": ResonatorSpec(
        name="metahawk_clone_srr_x2347_y1761_w050_g050",
        family="srr",
        outer_x_mm=2.347,
        outer_y_mm=1.761,
        width_mm=0.50,
        gap_mm=0.50,
        note="Slightly oversized SRR diagnostic point to bracket the 60 GHz crossing.",
    ),
    "srr_x2378_y1784_g050": ResonatorSpec(
        name="metahawk_clone_srr_x2378_y1784_w050_g050",
        family="srr",
        outer_x_mm=2.378,
        outer_y_mm=1.784,
        width_mm=0.50,
        gap_mm=0.50,
        note="Planar SRR extrapolated from the copied-Floquet 60.45 GHz point to center the notch near 60 GHz.",
    ),
    "srr_x2378_y1784_g050_d015": ResonatorSpec(
        name="metahawk_clone_srr_x2378_y1784_w050_g050_d015",
        family="srr",
        outer_x_mm=2.378,
        outer_y_mm=1.784,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="Centered planar SRR with thinner conductor height to reduce external coupling and narrow the notch.",
    ),
    "srr_x2378_y1784_g050_d010": ResonatorSpec(
        name="metahawk_clone_srr_x2378_y1784_w050_g050_d010",
        family="srr",
        outer_x_mm=2.378,
        outer_y_mm=1.784,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.10,
        note="Aggressively thinned centered planar SRR to bracket coupling reduction.",
    ),
    "srr_x2366_y1775_g050_d015": ResonatorSpec(
        name="metahawk_clone_srr_x2366_y1775_w050_g050_d015",
        family="srr",
        outer_x_mm=2.366,
        outer_y_mm=1.775,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="Slightly shrunken thin SRR to compensate any red shift from the lower conductor height.",
    ),
    "strict60_single_srr_x2374_y1781_g050": ResonatorSpec(
        name="metahawk_clone_strict60_single_srr_x2374_y1781_w050_g050",
        family="srr",
        outer_x_mm=2.374,
        outer_y_mm=1.781,
        width_mm=0.50,
        gap_mm=0.50,
        note="Single-layer planar SRR, no broadside pair. Lower-side fine bracket from the solved 60.45/59.95 GHz SRR trend.",
    ),
    "strict60_single_srr_x2376_y1783_g050": ResonatorSpec(
        name="metahawk_clone_strict60_single_srr_x2376_y1783_w050_g050",
        family="srr",
        outer_x_mm=2.376,
        outer_y_mm=1.783,
        width_mm=0.50,
        gap_mm=0.50,
        note="Single-layer planar SRR, no broadside pair. Interpolated target from the solved single-SRR trend for a 60.00 GHz notch.",
    ),
    "strict60_single_srr_x2378_y1784_g050": ResonatorSpec(
        name="metahawk_clone_strict60_single_srr_x2378_y1784_w050_g050",
        family="srr",
        outer_x_mm=2.378,
        outer_y_mm=1.784,
        width_mm=0.50,
        gap_mm=0.50,
        note="Single-layer planar SRR, no broadside pair. Upper-side fine bracket matching the previously solved 59.95 GHz geometry.",
    ),
    "cutwire_y_l157_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l157_w050",
        family="cutwire_y",
        length_mm=1.570,
        width_mm=0.50,
        note="Cut-wire rotated to match MetaHawk top mode 1 polarization; length scaled from the mode-2 62.15 GHz notch.",
    ),
    "cutwire_y_l158_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l158_w050",
        family="cutwire_y",
        length_mm=1.580,
        width_mm=0.50,
        note="Cut-wire y-axis retune sweep point; longer length should red-shift the 61.15 GHz notch toward 60 GHz.",
    ),
    "cutwire_y_l159_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l159_w050",
        family="cutwire_y",
        length_mm=1.590,
        width_mm=0.50,
        note="Cut-wire y-axis retune sweep point near the 60 GHz scale estimate.",
    ),
    "cutwire_y_l160_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l160_w050",
        family="cutwire_y",
        length_mm=1.600,
        width_mm=0.50,
        note="Cut-wire y-axis retune target from L_new = 1.57 * 61.15 / 60.",
    ),
    "cutwire_y_l161_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l161_w050",
        family="cutwire_y",
        length_mm=1.610,
        width_mm=0.50,
        note="Cut-wire y-axis retune sweep point to bracket below 60 GHz.",
    ),
    "cutwire_y_l162_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l162_w050",
        family="cutwire_y",
        length_mm=1.620,
        width_mm=0.50,
        note="Cut-wire y-axis retune sweep point; deliberately long to show red-shift trend.",
    ),
    "cutwire_y_l1625_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l1625_w050",
        family="cutwire_y",
        length_mm=1.625,
        width_mm=0.50,
        note="Cut-wire y-axis fine retune point between the 60.45 GHz and expected 60 GHz crossing.",
    ),
    "cutwire_y_l163_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l163_w050",
        family="cutwire_y",
        length_mm=1.630,
        width_mm=0.50,
        note="Cut-wire y-axis fine retune target from the first-pass HFSS slope.",
    ),
    "cutwire_y_l1635_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l1635_w050",
        family="cutwire_y",
        length_mm=1.635,
        width_mm=0.50,
        note="Cut-wire y-axis fine retune point to bracket a red-shift below 60 GHz.",
    ),
    "cutwire_y_l16375_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l16375_w050",
        family="cutwire_y",
        length_mm=1.6375,
        width_mm=0.50,
        note="Cut-wire y-axis midpoint between the 60.05 GHz and 59.95 GHz solves, intended to center the sampled notch at 60.00 GHz.",
    ),
    "cutwire_y_l164_w050": ResonatorSpec(
        name="metahawk_clone_cutwire_y_l164_w050",
        family="cutwire_y",
        length_mm=1.640,
        width_mm=0.50,
        note="Cut-wire y-axis fine retune point; deliberately long side of the 60 GHz bracket.",
    ),
    "cutwire_pair_y_l160_l150_s080": ResonatorSpec(
        name="metahawk_clone_cutwire_pair_y_l160_l150_s080_w050",
        family="cutwire_pair_y",
        length_mm=1.600,
        length2_mm=1.500,
        separation_mm=0.80,
        width_mm=0.50,
        note="Asymmetric y-cutwire pair: bright/dark coupled pair intended to narrow the stop-band by Fano cancellation.",
    ),
    "cutwire_pair_y_l160_l155_s080": ResonatorSpec(
        name="metahawk_clone_cutwire_pair_y_l160_l155_s080_w050",
        family="cutwire_pair_y",
        length_mm=1.600,
        length2_mm=1.550,
        separation_mm=0.80,
        width_mm=0.50,
        note="Weakly asymmetric y-cutwire pair with closer resonant lengths for a narrower coupled-mode notch.",
    ),
    "srr_vloop_cap_y185_z150_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_vloop_cap_y185_z150_c080_w050_g050_d050",
        family="srr_vloop",
        outer_y_mm=1.850,
        outer_z_mm=1.500,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Compact 3D SRR with capacitive gap stubs: smaller radiating loop area, LC restored by printable capacitance.",
    ),
    "srr_vloop_cap_y185_z150_c080_g050_d030": ResonatorSpec(
        name="metahawk_clone_srr_vloop_cap_y185_z150_c080_w050_g050_d030",
        family="srr_vloop",
        outer_y_mm=1.850,
        outer_z_mm=1.500,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.30,
        note="Same LC geometry as the 60.1 GHz compact SRR, with reduced x-depth to lower external Floquet coupling.",
    ),
    "srr_vloop_cap_y185_z150_c080_g050_d020": ResonatorSpec(
        name="metahawk_clone_srr_vloop_cap_y185_z150_c080_w050_g050_d020",
        family="srr_vloop",
        outer_y_mm=1.850,
        outer_z_mm=1.500,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Same LC geometry as the 60.1 GHz compact SRR, with minimum practical layer-depth for weaker coupling.",
    ),
    "srr_vloop_cap_y200_z155_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_vloop_cap_y200_z155_c080_w050_g050_d050",
        family="srr_vloop",
        outer_y_mm=2.000,
        outer_z_mm=1.550,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Slightly larger capacitive 3D SRR to bracket the compact-cap resonance around 60 GHz.",
    ),
    "srr_vloop_dgap_y185_z150_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_vloop_dgap_y185_z150_c080_w050_g050_d050",
        family="srr_vloop_doublegap",
        outer_y_mm=1.850,
        outer_z_mm=1.500,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Balanced double-gap 3D SRR: mirrored capacitive gaps reduce the bright electric dipole for a narrower notch.",
    ),
    "srr_vloop_dgap_y200_z155_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_vloop_dgap_y200_z155_c080_w050_g050_d050",
        family="srr_vloop_doublegap",
        outer_y_mm=2.000,
        outer_z_mm=1.550,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Larger balanced double-gap 3D SRR to bracket the double-gap LC resonance.",
    ),
    "strict60_srr_vloop_dgap_y192_z153_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_strict60_srr_vloop_dgap_y192_z153_c080_w050_g050_d050",
        family="srr_vloop_doublegap",
        outer_y_mm=1.920,
        outer_z_mm=1.530,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Interpolated balanced double-gap SRR between the solved 61.45 GHz and 58.40 GHz brackets.",
    ),
    "strict60_srr_vloop_dgap_y192_z153_c080_g050_d030": ResonatorSpec(
        name="metahawk_clone_strict60_srr_vloop_dgap_y192_z153_c080_w050_g050_d030",
        family="srr_vloop_doublegap",
        outer_y_mm=1.920,
        outer_z_mm=1.530,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.30,
        note="Balanced double-gap SRR with reduced x-depth to test whether weaker external coupling recovers sidebands.",
    ),
    "strict60_srr_vloop_dgap_y192_z153_c080_g050_d020": ResonatorSpec(
        name="metahawk_clone_strict60_srr_vloop_dgap_y192_z153_c080_w050_g050_d020",
        family="srr_vloop_doublegap",
        outer_y_mm=1.920,
        outer_z_mm=1.530,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Minimum-depth balanced double-gap SRR bracket for a sharper 60 GHz dark-mode notch.",
    ),
    "strict60_srr_vloop_cap_y184_z149_c080_g050_d015": ResonatorSpec(
        name="metahawk_clone_strict60_srr_vloop_cap_y184_z149_c080_w050_g050_d015",
        family="srr_vloop",
        outer_y_mm=1.840,
        outer_z_mm=1.490,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="Capacitive 3D SRR, slightly shrunken and thinned from the solved cap-loop family to target 60 GHz with weaker coupling.",
    ),
    "strict60_srr_vloop_cap_y183_z148_c080_g050_d010": ResonatorSpec(
        name="metahawk_clone_strict60_srr_vloop_cap_y183_z148_c080_w050_g050_d010",
        family="srr_vloop",
        outer_y_mm=1.830,
        outer_z_mm=1.480,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.10,
        note="Aggressively weak capacitive 3D SRR bracket; risks shallow depth but should test sideband recovery.",
    ),
    "srr_xzloop_cap_x185_z150_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_cap_x185_z150_c080_w050_g050_d050",
        family="srr_xzloop",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Compact capacitive loop rotated into the x-z plane for weaker side coupling to MetaHawk top mode 1.",
    ),
    "srr_xzloop_cap_x200_z155_c080_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_cap_x200_z155_c080_w050_g050_d050",
        family="srr_xzloop",
        outer_x_mm=2.000,
        outer_z_mm=1.550,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Larger x-z capacitive loop to bracket the rotated weak-coupling resonance.",
    ),
    "srr_xzloop_coupled_l120_x110": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_coupled_l120_x110_w050",
        family="srr_xzloop_coupled_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.10,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Dark x-z capacitive SRR plus weak off-resonant y-cutwire coupler; intended Fano/narrow notch.",
    ),
    "srr_xzloop_coupled_l135_x110": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_coupled_l135_x110_w050",
        family="srr_xzloop_coupled_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.35,
        separation_mm=1.10,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Longer weak y-cutwire coupler for stronger external coupling into the dark x-z SRR.",
    ),
    "srr_xzloop_coupled_l120_x130": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_coupled_l120_x130_w050",
        family="srr_xzloop_coupled_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.30,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Same dark x-z SRR with larger y-wire offset for weaker coupling and better sideband recovery.",
    ),
    "srr_xzloop_coupled_l120_x125": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_coupled_l120_x125_w050",
        family="srr_xzloop_coupled_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.25,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Dark x-z capacitive SRR plus y-wire coupler with 0.325 mm clearance from the loop sidewall.",
    ),
    "srr_xzloop_coupled_l135_x125": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_coupled_l135_x125_w050",
        family="srr_xzloop_coupled_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.35,
        separation_mm=1.25,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Longer y-wire coupler with the same non-intersecting clearance from the dark loop.",
    ),
    "srr_xzloop_coupled_l120_x145": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_coupled_l120_x145_w050",
        family="srr_xzloop_coupled_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.45,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Further-offset y-wire coupler for a weak-coupling bracket.",
    ),
    "srr_xzloop_gapwire_l120_x100": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_gapwire_l120_x100_w050",
        family="srr_xzloop_gap_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.00,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Dark x-z SRR with a y-wire coupler placed through the split-gap height for stronger but localized coupling.",
    ),
    "srr_xzloop_gapwire_l135_x100": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_gapwire_l135_x100_w050",
        family="srr_xzloop_gap_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.35,
        separation_mm=1.00,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Longer gap-height y-wire coupler for stronger excitation of the dark x-z SRR.",
    ),
    "srr_xzloop_gapwire_l120_x110": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_gapwire_l120_x110_w050",
        family="srr_xzloop_gap_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.10,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Gap-height y-wire coupler with slightly weaker x-offset coupling.",
    ),
    "srr_xzloop_gapwire_l120_x125": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_gapwire_l120_x125_w050",
        family="srr_xzloop_gap_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.20,
        separation_mm=1.25,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Gap-height y-wire coupler with x-clearance from the dark loop sidewall.",
    ),
    "srr_xzloop_gapwire_l135_x125": ResonatorSpec(
        name="metahawk_clone_srr_xzloop_gapwire_l135_x125_w050",
        family="srr_xzloop_gap_ywire",
        outer_x_mm=1.850,
        outer_z_mm=1.500,
        length_mm=1.35,
        separation_mm=1.25,
        cap_len_mm=0.80,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Longer gap-height y-wire coupler with x-clearance from the dark loop sidewall.",
    ),
    "bc_srr_x160_y120_sep035": ResonatorSpec(
        name="metahawk_clone_bc_srr_x160_y120_sep035_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=1.600,
        outer_y_mm=1.200,
        separation_mm=0.35,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Broadside-coupled two-layer SRR with mirrored gaps; compact high-capacitance bracket.",
    ),
    "bc_srr_x180_y135_sep035": ResonatorSpec(
        name="metahawk_clone_bc_srr_x180_y135_sep035_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=1.800,
        outer_y_mm=1.350,
        separation_mm=0.35,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Mid-size broadside-coupled two-layer SRR with mirrored gaps.",
    ),
    "bc_srr_x200_y150_sep035": ResonatorSpec(
        name="metahawk_clone_bc_srr_x200_y150_sep035_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.000,
        outer_y_mm=1.500,
        separation_mm=0.35,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Larger broadside-coupled two-layer SRR to bracket the 60 GHz resonance.",
    ),
    "bc_srr_x212_y159_sep035": ResonatorSpec(
        name="metahawk_clone_bc_srr_x212_y159_sep035_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.120,
        outer_y_mm=1.590,
        separation_mm=0.35,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Broadside SRR scaled from the x200/y150 high-edge rolloff toward 60 GHz.",
    ),
    "bc_srr_x220_y165_sep035": ResonatorSpec(
        name="metahawk_clone_bc_srr_x220_y165_sep035_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.200,
        outer_y_mm=1.650,
        separation_mm=0.35,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Slightly larger broadside SRR bracket point.",
    ),
    "bc_srr_x212_y159_sep020": ResonatorSpec(
        name="metahawk_clone_bc_srr_x212_y159_sep020_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.120,
        outer_y_mm=1.590,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Same broadside SRR with smaller layer separation for stronger capacitance/lower resonance.",
    ),
    "bc_srr_x218_y164_sep020": ResonatorSpec(
        name="metahawk_clone_bc_srr_x218_y164_sep020_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.180,
        outer_y_mm=1.640,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Measured broadside sep020 resonance scaled toward 60 GHz; small bracket.",
    ),
    "bc_srr_x220_y165_sep020": ResonatorSpec(
        name="metahawk_clone_bc_srr_x220_y165_sep020_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.200,
        outer_y_mm=1.650,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Measured broadside sep020 62.25 GHz point scaled by 62.25/60 to target 60 GHz.",
    ),
    "bc_srr_x222_y167_sep020": ResonatorSpec(
        name="metahawk_clone_bc_srr_x222_y167_sep020_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.220,
        outer_y_mm=1.670,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Slightly larger sep020 broadside SRR bracket point.",
    ),
    "bc_srr_x225_y169_sep020": ResonatorSpec(
        name="metahawk_clone_bc_srr_x225_y169_sep020_w050_g050",
        family="broadside_srr_pair",
        outer_x_mm=2.250,
        outer_y_mm=1.690,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Sep020 broadside SRR scaled from the 60.75 GHz notch to target 60 GHz.",
    ),
    "bc_srr_x225_y169_sep020_d015": ResonatorSpec(
        name="metahawk_clone_bc_srr_x225_y169_sep020_w050_g050_d015",
        family="broadside_srr_pair",
        outer_x_mm=2.250,
        outer_y_mm=1.690,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="Centered broadside SRR with lower conductor height to reduce external coupling.",
    ),
    "bc_srr_x225_y169_sep020_d010": ResonatorSpec(
        name="metahawk_clone_bc_srr_x225_y169_sep020_w050_g050_d010",
        family="broadside_srr_pair",
        outer_x_mm=2.250,
        outer_y_mm=1.690,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.10,
        note="Aggressively thinned centered broadside SRR coupling bracket.",
    ),
    "bc_srr_x226_y170_sep020_d020": ResonatorSpec(
        name="metahawk_clone_bc_srr_x226_y170_sep020_w050_g050_d020",
        family="broadside_srr_pair",
        outer_x_mm=2.260,
        outer_y_mm=1.700,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Broadside SRR scaled from the measured 60.30 GHz notch to center the stop-band at 60 GHz.",
    ),
    "bc_srr_x2276_y1710_sep020_d010": ResonatorSpec(
        name="metahawk_clone_bc_srr_x2276_y1710_sep020_w050_g050_d010",
        family="broadside_srr_pair",
        outer_x_mm=2.276,
        outer_y_mm=1.710,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.10,
        note="Thin broadside SRR scaled from the d010 60.70 GHz notch to recover depth at 60 GHz with weaker coupling.",
    ),
    "bc_srr_x2266_y1702_sep020_d015": ResonatorSpec(
        name="metahawk_clone_bc_srr_x2266_y1702_sep020_w050_g050_d015",
        family="broadside_srr_pair",
        outer_x_mm=2.266,
        outer_y_mm=1.702,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="d015 broadside SRR scaled from the 60.45 GHz notch to put the thinner-coupled resonance at 60 GHz.",
    ),
    "strict60_bc_srr_x227_y1704_sep020_d020": ResonatorSpec(
        name="metahawk_clone_strict60_bc_srr_x227_y1704_sep020_w050_g050_d020",
        family="broadside_srr_pair",
        outer_x_mm=2.270,
        outer_y_mm=1.704,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Trend-based recenter of the best broadside d020 notch from 60.30 GHz toward 60.0 GHz.",
    ),
    "strict60_bc_srr_x228_y1712_sep020_d015": ResonatorSpec(
        name="metahawk_clone_strict60_bc_srr_x228_y1712_sep020_w050_g050_d015",
        family="broadside_srr_pair",
        outer_x_mm=2.280,
        outer_y_mm=1.712,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="Weaker d015 broadside coupling, resized from the 60.45 GHz point to center near 60 GHz.",
    ),
    "strict60_bc_srr_x230_y1728_sep020_d010": ResonatorSpec(
        name="metahawk_clone_strict60_bc_srr_x230_y1728_sep020_w050_g050_d010",
        family="broadside_srr_pair",
        outer_x_mm=2.300,
        outer_y_mm=1.728,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.10,
        note="Aggressively weak d010 broadside coupling, enlarged to pull the 60.70 GHz thin-layer notch down to 60 GHz.",
    ),
    "strict60_bc_srr_x232_y174_sep020_d010_g060": ResonatorSpec(
        name="metahawk_clone_strict60_bc_srr_x232_y174_sep020_w050_g060_d010",
        family="broadside_srr_pair",
        outer_x_mm=2.320,
        outer_y_mm=1.740,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.60,
        conductor_t_mm=0.10,
        note="Thin broadside SRR with a 0.60 mm gap to reduce shoulder loading while size compensates the higher LC frequency.",
    ),
    "strict60_bc_srr_x228_y1712_sep020_d015_topshift_x010": ResonatorSpec(
        name="metahawk_clone_strict60_bc_srr_x228_y1712_sep020_w050_g050_d015_topshift_x010",
        family="broadside_srr_pair",
        outer_x_mm=2.280,
        outer_y_mm=1.712,
        separation_mm=0.20,
        top_x_offset_mm=0.10,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.15,
        note="Offset-top broadside SRR: weaker bright-mode overlap to test sideband recovery without changing printable trace width.",
    ),
    "strict60_bc_srr_x230_y1728_sep020_d010_topshift_x015": ResonatorSpec(
        name="metahawk_clone_strict60_bc_srr_x230_y1728_sep020_w050_g050_d010_topshift_x015",
        family="broadside_srr_pair",
        outer_x_mm=2.300,
        outer_y_mm=1.728,
        separation_mm=0.20,
        top_x_offset_mm=0.15,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.10,
        note="Offset-top d010 broadside SRR bracket for a narrower trapped-mode/Fano notch near 60 GHz.",
    ),
    "bc_srr_x230_y173_sep020_g060": ResonatorSpec(
        name="metahawk_clone_bc_srr_x230_y173_sep020_w050_g060",
        family="broadside_srr_pair",
        outer_x_mm=2.300,
        outer_y_mm=1.730,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.60,
        conductor_t_mm=0.20,
        note="Larger 0.60 mm gap broadside SRR; weaker capacitance is size-compensated to target 60 GHz.",
    ),
    "bc_srr_x232_y174_sep020_g070": ResonatorSpec(
        name="metahawk_clone_bc_srr_x232_y174_sep020_w050_g070",
        family="broadside_srr_pair",
        outer_x_mm=2.320,
        outer_y_mm=1.740,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.70,
        conductor_t_mm=0.20,
        note="0.70 mm gap broadside SRR bracket for reduced gap capacitance and reduced shoulder coupling.",
    ),
    "bc_srr_x226_y170_sep020_top096": ResonatorSpec(
        name="metahawk_clone_bc_srr_x226_y170_sep020_w050_g050_top096",
        family="broadside_srr_pair",
        outer_x_mm=2.260,
        outer_y_mm=1.700,
        separation_mm=0.20,
        top_scale=0.96,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Asymmetric broadside SRR pair: slightly detuned top ring to test Fano-like shoulder cancellation.",
    ),
    "bc_srr_x226_y170_sep020_top104": ResonatorSpec(
        name="metahawk_clone_bc_srr_x226_y170_sep020_w050_g050_top104",
        family="broadside_srr_pair",
        outer_x_mm=2.260,
        outer_y_mm=1.700,
        separation_mm=0.20,
        top_scale=1.04,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.20,
        note="Asymmetric broadside SRR pair with a lower-frequency top ring to bracket trapped-mode splitting.",
    ),
    "bc_srr_x226_y170_sep020_g050_g065": ResonatorSpec(
        name="metahawk_clone_bc_srr_x226_y170_sep020_w050_g050_g065top",
        family="broadside_srr_pair",
        outer_x_mm=2.260,
        outer_y_mm=1.700,
        separation_mm=0.20,
        width_mm=0.50,
        gap_mm=0.50,
        gap2_mm=0.65,
        conductor_t_mm=0.20,
        note="Asymmetric broadside SRR pair with unequal top/bottom gaps to perturb the dark-mode coupling.",
    ),
    "srr_vloop_y2265_z170_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_vloop_y2265_z170_w050_g050_d050",
        family="srr_vloop",
        outer_y_mm=2.265,
        outer_z_mm=1.700,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="3D printable SRR copied from the prior MetaClaw strict-60 geometry, placed in the y-z plane for magnetic Floquet coupling.",
    ),
    "srr_vloop_y230_z170_g050_d050": ResonatorSpec(
        name="metahawk_clone_srr_vloop_y230_z170_w050_g050_d050",
        family="srr_vloop",
        outer_y_mm=2.300,
        outer_z_mm=1.700,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Slightly longer 3D y-z SRR to bracket the 60 GHz point in the copied Floquet fixture.",
    ),
    "toroid_vloop_y230_z165_o030_d050": ResonatorSpec(
        name="metahawk_clone_toroid_vloop_y230_z165_o030_w050_d050",
        family="toroid_vloop",
        outer_y_mm=2.300,
        outer_z_mm=1.650,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="3D toroid-like loop from the prior MetaClaw geometry, translated into the copied MetaHawk Floquet cell.",
    ),
    "toroid_vloop_y240_z172_d050": ResonatorSpec(
        name="metahawk_clone_toroid_vloop_y240_z172_w050_d050",
        family="toroid_vloop",
        outer_y_mm=2.400,
        outer_z_mm=1.720,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Toroid vertical-loop retune point; scaled up from the 63.5 GHz high-edge notch toward 60 GHz.",
    ),
    "toroid_vloop_y245_z175_d050": ResonatorSpec(
        name="metahawk_clone_toroid_vloop_y245_z175_w050_d050",
        family="toroid_vloop",
        outer_y_mm=2.450,
        outer_z_mm=1.750,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Toroid vertical-loop retune point near the 63.5/60 scale estimate.",
    ),
    "toroid_vloop_y250_z175_d050": ResonatorSpec(
        name="metahawk_clone_toroid_vloop_y250_z175_w050_d050",
        family="toroid_vloop",
        outer_y_mm=2.500,
        outer_z_mm=1.750,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Toroid vertical-loop retune point with additional y-span loading.",
    ),
    "toroid_vloop_y255_z180_d050": ResonatorSpec(
        name="metahawk_clone_toroid_vloop_y255_z180_w050_d050",
        family="toroid_vloop",
        outer_y_mm=2.550,
        outer_z_mm=1.800,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Toroid vertical-loop retune point at the 2.0 mm total height limit.",
    ),
    "toroid_vloop_y260_z180_d050": ResonatorSpec(
        name="metahawk_clone_toroid_vloop_y260_z180_w050_d050",
        family="toroid_vloop",
        outer_y_mm=2.600,
        outer_z_mm=1.800,
        width_mm=0.50,
        gap_mm=0.50,
        conductor_t_mm=0.50,
        note="Toroid vertical-loop retune point with maximum tested y-span at printable height.",
    ),
    "cutwire": ResonatorSpec(
        name="metahawk_clone_cutwire_l151_w050",
        family="cutwire",
        length_mm=1.515,
        width_mm=0.50,
        note="PLA/air effective-index MetaSticker cut-wire length with 0.50 mm printable trace.",
    ),
    "toroid": ResonatorSpec(
        name="metahawk_clone_toroid_y230_x165_w050",
        family="toroid",
        outer_x_mm=2.30,
        outer_y_mm=1.65,
        width_mm=0.50,
        gap_mm=0.50,
        note="Printable toroid-like coupled-loop cell inserted into exact MetaHawk dual-Floquet template.",
    ),
    "fhx_r035_n100_h150_c050_gap060_l060": ResonatorSpec(
        name="metahawk_clone_fhx_r035_n100_h150_c050_gap060_l060_w050",
        family="floating_helix_fano",
        helix_radius_mm=0.35,
        helix_turns=1.00,
        helix_height_mm=1.50,
        cap_size_mm=0.50,
        coupler_gap_mm=0.60,
        coupler_len_mm=0.60,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Passive printable floating helix in the copied MetaHawk Floquet fixture; weak 0.60 mm y-bar coupler.",
    ),
    "fhx_r040_n100_h150_c050_gap060_l060": ResonatorSpec(
        name="metahawk_clone_fhx_r040_n100_h150_c050_gap060_l060_w050",
        family="floating_helix_fano",
        helix_radius_mm=0.40,
        helix_turns=1.00,
        helix_height_mm=1.50,
        cap_size_mm=0.50,
        coupler_gap_mm=0.60,
        coupler_len_mm=0.60,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Radius-up floating helix bracket for the 60 GHz Floquet transmission notch.",
    ),
    "fhx_r045_n100_h150_c050_gap060_l060": ResonatorSpec(
        name="metahawk_clone_fhx_r045_n100_h150_c050_gap060_l060_w050",
        family="floating_helix_fano",
        helix_radius_mm=0.45,
        helix_turns=1.00,
        helix_height_mm=1.50,
        cap_size_mm=0.50,
        coupler_gap_mm=0.60,
        coupler_len_mm=0.60,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Larger-radius floating helix bracket; more inductance and electrical length should lower the resonance.",
    ),
    "fhx_r040_n125_h150_c050_gap060_l060": ResonatorSpec(
        name="metahawk_clone_fhx_r040_n125_h150_c050_gap060_l060_w050",
        family="floating_helix_fano",
        helix_radius_mm=0.40,
        helix_turns=1.25,
        helix_height_mm=1.50,
        cap_size_mm=0.50,
        coupler_gap_mm=0.60,
        coupler_len_mm=0.60,
        width_mm=0.50,
        support_t_mm=0.20,
        note="More-turn floating helix bracket; increases L and current path for a lower-frequency LC/line resonance.",
    ),
    "fhx_r040_n100_h120_c065_gap060_l060": ResonatorSpec(
        name="metahawk_clone_fhx_r040_n100_h120_c065_gap060_l060_w050",
        family="floating_helix_fano",
        helix_radius_mm=0.40,
        helix_turns=1.00,
        helix_height_mm=1.20,
        cap_size_mm=0.65,
        coupler_gap_mm=0.60,
        coupler_len_mm=0.60,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Shorter helix with a small printable end-cap paddle to test capacitively lowered 60 GHz response.",
    ),
    "fhx_r040_n100_h150_c050_gap080_l060": ResonatorSpec(
        name="metahawk_clone_fhx_r040_n100_h150_c050_gap080_l060_w050",
        family="floating_helix_fano",
        helix_radius_mm=0.40,
        helix_turns=1.00,
        helix_height_mm=1.50,
        cap_size_mm=0.50,
        coupler_gap_mm=0.80,
        coupler_len_mm=0.60,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Weaker-coupled version of the r040/n100/h150 floating helix to recover Floquet sidebands if the notch is broad.",
    ),
    "fhy_r025_n050_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r025_n050_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.25,
        helix_turns=0.50,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Passive lying helix: axis follows MetaHawk top-mode-1 E-field, wire path near PLA half-wave at 60 GHz.",
    ),
    "fhy_r030_n050_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r030_n050_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.30,
        helix_turns=0.50,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Lying helix with about 1.5 mm conductor path, bracketed for 60 GHz in PLA/air loading.",
    ),
    "fhy_r035_n050_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r035_n050_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.35,
        helix_turns=0.50,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Lying helix with longer electrical path to red-shift the 60 GHz bracket.",
    ),
    "fhy_r030_n050_l140_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r030_n050_l140_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.30,
        helix_turns=0.50,
        helix_height_mm=1.40,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Longer-axis lying helix; same turn count, lower expected resonance.",
    ),
    "fhy_r030_n075_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r030_n075_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.30,
        helix_turns=0.75,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="More-turn lying helix with higher inductance and path length; should bracket lower than the 0.5-turn case.",
    ),
    "fhy_r025_n075_l120_c065": ResonatorSpec(
        name="metahawk_clone_fhy_r025_n075_l120_c065_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.25,
        helix_turns=0.75,
        helix_height_mm=1.20,
        cap_size_mm=0.65,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Lying helix with larger end paddles to raise capacitance without increasing planar footprint much.",
    ),
    "fhy_r045_n075_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r045_n075_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.45,
        helix_turns=0.75,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Larger lying helix; about 2.4 mm wire path, close to a free-space half-wave at 60 GHz.",
    ),
    "fhy_r055_n075_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r055_n075_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.55,
        helix_turns=0.75,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Larger-radius lying helix with stronger electric/magnetic cross section while staying below 2 mm total height.",
    ),
    "fhy_r065_n075_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r065_n075_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.65,
        helix_turns=0.75,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Maximum-height printable lying helix bracket; 2.0 mm total z envelope with 0.5 mm trace.",
    ),
    "fhy_r050_n100_l120_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r050_n100_l120_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.50,
        helix_turns=1.00,
        helix_height_mm=1.20,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="One-turn lying helix; longer current path to bracket red-shifted 60 GHz behavior.",
    ),
    "fhy_r055_n100_l100_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r055_n100_l100_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.55,
        helix_turns=1.00,
        helix_height_mm=1.00,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Tighter-pitch one-turn lying helix, still printable with a 0.5 mm trace.",
    ),
    "fhy_r060_n050_l120_c065": ResonatorSpec(
        name="metahawk_clone_fhy_r060_n050_l120_c065_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.60,
        helix_turns=0.50,
        helix_height_mm=1.20,
        cap_size_mm=0.65,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Large half-turn lying helix with larger capacitive end paddles; designed for stronger but still selective coupling.",
    ),
    "fhy_r025_n050_l200_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r025_n050_l200_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.25,
        helix_turns=0.50,
        helix_height_mm=2.00,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Long-axis helix-loaded dipole; 2 mm E-field projection with printable 0.5 mm helix load.",
    ),
    "fhy_r030_n050_l200_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r030_n050_l200_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.30,
        helix_turns=0.50,
        helix_height_mm=2.00,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Long-axis lying helix with slightly stronger inductive loading than the 0.25 mm radius version.",
    ),
    "fhy_r035_n075_l200_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r035_n075_l200_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.35,
        helix_turns=0.75,
        helix_height_mm=2.00,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Long-axis 0.75-turn helix-loaded dipole, bracketing the expected 60 GHz loaded resonance.",
    ),
    "fhy_r045_n075_l200_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r045_n075_l200_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.45,
        helix_turns=0.75,
        helix_height_mm=2.00,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Long-axis larger-radius helix-loaded dipole for lower-frequency/stronger-coupling bracket.",
    ),
    "fhy_r030_n100_l180_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r030_n100_l180_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.30,
        helix_turns=1.00,
        helix_height_mm=1.80,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="One-turn long-axis helix-loaded dipole with 1.8 mm E-field projection.",
    ),
    "fhy_r025_n050_l240_c050": ResonatorSpec(
        name="metahawk_clone_fhy_r025_n050_l240_c050_w050",
        family="floating_helix_y_fano",
        helix_radius_mm=0.25,
        helix_turns=0.50,
        helix_height_mm=2.40,
        cap_size_mm=0.50,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Longest printable E-field-projected lying helix bracket that remains inside the copied 3.96 mm Floquet cell.",
    ),
    "sphelix_o100_i025_n075_z020": ResonatorSpec(
        name="metahawk_clone_sphelix_o100_i025_n075_z020_w050",
        family="spiral_helix_fss",
        helix_radius_mm=1.00,
        helix_turns=0.75,
        helix_height_mm=0.20,
        cap_size_mm=0.25,
        width_mm=0.50,
        support_t_mm=0.20,
        note="3D spiral-helix FSS: compact Archimedean spiral with a small z-rise for stronger normal-incidence coupling.",
    ),
    "sphelix_o115_i025_n075_z020": ResonatorSpec(
        name="metahawk_clone_sphelix_o115_i025_n075_z020_w050",
        family="spiral_helix_fss",
        helix_radius_mm=1.15,
        helix_turns=0.75,
        helix_height_mm=0.20,
        cap_size_mm=0.25,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Slightly larger 0.75-turn 3D spiral-helix FSS, bracketing lower resonance.",
    ),
    "sphelix_o130_i025_n075_z020": ResonatorSpec(
        name="metahawk_clone_sphelix_o130_i025_n075_z020_w050",
        family="spiral_helix_fss",
        helix_radius_mm=1.30,
        helix_turns=0.75,
        helix_height_mm=0.20,
        cap_size_mm=0.25,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Larger 0.75-turn spiral-helix FSS with printable radial clearance.",
    ),
    "sphelix_o130_i025_n100_z020": ResonatorSpec(
        name="metahawk_clone_sphelix_o130_i025_n100_z020_w050",
        family="spiral_helix_fss",
        helix_radius_mm=1.30,
        helix_turns=1.00,
        helix_height_mm=0.20,
        cap_size_mm=0.25,
        width_mm=0.50,
        support_t_mm=0.20,
        note="One-turn 3D spiral-helix FSS; higher inductance and path length.",
    ),
    "sphelix_o115_i025_n100_z050": ResonatorSpec(
        name="metahawk_clone_sphelix_o115_i025_n100_z050_w050",
        family="spiral_helix_fss",
        helix_radius_mm=1.15,
        helix_turns=1.00,
        helix_height_mm=0.50,
        cap_size_mm=0.25,
        width_mm=0.50,
        support_t_mm=0.20,
        note="One-turn 3D spiral-helix FSS with larger vertical rise for more 3D current path.",
    ),
    "sphelix_o140_i025_n100_z050": ResonatorSpec(
        name="metahawk_clone_sphelix_o140_i025_n100_z050_w050",
        family="spiral_helix_fss",
        helix_radius_mm=1.40,
        helix_turns=1.00,
        helix_height_mm=0.50,
        cap_size_mm=0.25,
        width_mm=0.50,
        support_t_mm=0.20,
        note="Largest one-turn spiral-helix FSS bracket that keeps the cell below 3.4 mm cross-section and 1.2 mm height.",
    ),
    "boxhelix_y_l150_x090_z050": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l150_x090_z050_w050",
        family="box_helix_y",
        length_mm=1.50,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Printable square-helix cutwire: three y-current sections joined by x/z turns, high-frequency bracket.",
    ),
    "boxhelix_y_l160_x090_z050": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l160_x090_z050_w050",
        family="box_helix_y",
        length_mm=1.60,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Printable square-helix cutwire scaled near the known 60 GHz y-cutwire resonance.",
    ),
    "boxhelix_y_l170_x090_z050": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l170_x090_z050_w050",
        family="box_helix_y",
        length_mm=1.70,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Longer square-helix cutwire to bracket the 60 GHz notch from below.",
    ),
    "boxhelix_y_l180_x090_z050": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l180_x090_z050_w050",
        family="box_helix_y",
        length_mm=1.80,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Longest compact square-helix cutwire bracket; still only 1.8 mm by 0.9 mm footprint.",
    ),
    "boxhelix_y_l155_x090_z050": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l155_x090_z050_w050",
        family="box_helix_y",
        length_mm=1.55,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Fine square-helix length bracket between the 62.15 and 60.50 GHz solved points.",
    ),
    "boxhelix_y_l163_x090_z050": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l163_x090_z050_w050",
        family="box_helix_y",
        length_mm=1.63,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Interpolated square-helix length targeting a 60 GHz notch from the solved 1.50/1.60/1.70 mm bracket.",
    ),
    "boxhelix_y_l150_x110_z080": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l150_x110_z080_w050",
        family="box_helix_y",
        length_mm=1.50,
        outer_x_mm=1.10,
        outer_z_mm=0.80,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Short-y square helix with more x/z loading to lower resonance while reducing broad y-dipole coupling.",
    ),
    "boxhelix_y_l150_x130_z080": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l150_x130_z080_w050",
        family="box_helix_y",
        length_mm=1.50,
        outer_x_mm=1.30,
        outer_z_mm=0.80,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Short-y square helix with stronger helical loading and the same 1.50 mm E-field projection.",
    ),
    "boxhelix_y_l155_x110_z080": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l155_x110_z080_w050",
        family="box_helix_y",
        length_mm=1.55,
        outer_x_mm=1.10,
        outer_z_mm=0.80,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Mid-y square helix with extra x/z loading, targeting 60 GHz with reduced oscillator strength.",
    ),
    "boxhelix_y_l155_x130_z080": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l155_x130_z080_w050",
        family="box_helix_y",
        length_mm=1.55,
        outer_x_mm=1.30,
        outer_z_mm=0.80,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Mid-y square helix with maximum extra x/z loading in this fine bracket.",
    ),
    "boxhelix_y_l150_x105_z060": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l150_x105_z060_w050",
        family="box_helix_y",
        length_mm=1.50,
        outer_x_mm=1.05,
        outer_z_mm=0.60,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Moderately loaded square helix: less bright y-length than the 60 GHz l163 case, tuned down from the l150 case.",
    ),
    "boxhelix_y_l150_x110_z060": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l150_x110_z060_w050",
        family="box_helix_y",
        length_mm=1.50,
        outer_x_mm=1.10,
        outer_z_mm=0.60,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Moderately loaded square helix with slightly stronger x loading than x105/z060.",
    ),
    "boxhelix_y_l150_x105_z070": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l150_x105_z070_w050",
        family="box_helix_y",
        length_mm=1.50,
        outer_x_mm=1.05,
        outer_z_mm=0.70,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Moderately loaded square helix with extra z loading to bracket the 60 GHz target.",
    ),
    "boxhelix_y_l152_x105_z060": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l152_x105_z060_w050",
        family="box_helix_y",
        length_mm=1.52,
        outer_x_mm=1.05,
        outer_z_mm=0.60,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Slightly longer moderate-loading square helix for the narrowed 60 GHz bracket.",
    ),
    "boxhelix_y_l152_x110_z060": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l152_x110_z060_w050",
        family="box_helix_y",
        length_mm=1.52,
        outer_x_mm=1.10,
        outer_z_mm=0.60,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Slightly longer square helix with moderate x loading, intended to recover notch depth without the l163 broad stopband.",
    ),
    "boxhelix_y_l155_x105_z060": ResonatorSpec(
        name="metahawk_clone_boxhelix_y_l155_x105_z060_w050",
        family="box_helix_y",
        length_mm=1.55,
        outer_x_mm=1.05,
        outer_z_mm=0.60,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Upper-y moderate-loading square helix, checking whether a small y increase restores a narrow 60 GHz notch.",
    ),
    "boxhelix_pair_l145_l163_s130": ResonatorSpec(
        name="metahawk_clone_boxhelix_pair_l145_l163_s130_w050",
        family="box_helix_pair_y",
        length_mm=1.45,
        length2_mm=1.63,
        separation_mm=1.30,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Fano-style square-helix pair: off-resonant bright helix plus 60 GHz dark helix.",
    ),
    "boxhelix_pair_l150_l163_s130": ResonatorSpec(
        name="metahawk_clone_boxhelix_pair_l150_l163_s130_w050",
        family="box_helix_pair_y",
        length_mm=1.50,
        length2_mm=1.63,
        separation_mm=1.30,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Fano-style square-helix pair using the 62 GHz and 60 GHz single-helix lengths.",
    ),
    "boxhelix_pair_l150_l160_s130": ResonatorSpec(
        name="metahawk_clone_boxhelix_pair_l150_l160_s130_w050",
        family="box_helix_pair_y",
        length_mm=1.50,
        length2_mm=1.60,
        separation_mm=1.30,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="Fano-style square-helix pair using the solved 62.15 and 60.50 GHz single-helix lengths.",
    ),
    "boxhelix_pair_l145_l160_s150": ResonatorSpec(
        name="metahawk_clone_boxhelix_pair_l145_l160_s150_w050",
        family="box_helix_pair_y",
        length_mm=1.45,
        length2_mm=1.60,
        separation_mm=1.50,
        outer_x_mm=0.90,
        outer_z_mm=0.50,
        width_mm=0.50,
        conductor_t_mm=0.20,
        support_t_mm=0.20,
        note="More weakly coupled Fano-style helix pair with larger lateral separation.",
    ),
}


def cleanup_output(project: Path) -> None:
    data_protocol.prepare_project(project)


def clone_template(project: Path) -> None:
    cleanup_output(project)
    shutil.copy2(SOURCE_TEMPLATE, project)


def set_materials(hfss: Hfss) -> None:
    for name in ("Bambu_PLA", "PLA_metahawk"):
        try:
            existing = {str(n).lower(): str(n) for n in hfss.materials.mat_names_aedt}
            mat = hfss.materials[existing[name.lower()]] if name.lower() in existing else hfss.materials.add_material(name)
        except Exception:
            mat = hfss.materials.add_material(name)
        mat.permittivity = BAMBU_PLA_EPSR
        mat.dielectric_loss_tangent = BAMBU_PLA_TAND
        mat.conductivity = 0.0


def delete_template_geometry(hfss: Hfss) -> None:
    keep = {"AirBox"}
    objects = [name for name in hfss.modeler.object_names if name not in keep]
    if objects:
        hfss.modeler.delete(objects)


def configure_variables(hfss: Hfss) -> None:
    # Preserve MetaHawk variable names so the copied boundaries/ports continue
    # to show the same scan/lattice parameterization in AEDT.
    hfss["period"] = "1.98mm"
    hfss["super"] = "2*period"
    hfss["ScanTheta"] = "0deg"
    hfss["ScanPhi"] = "0deg"


def configure_setup(hfss: Hfss) -> tuple[str, str]:
    analysis = hfss.odesign.GetModule("AnalysisSetup")
    try:
        analysis.EditSetup(
            "Setup1",
            [
                "NAME:Setup1",
                "SolveType:=",
                "Single",
                "Frequency:=",
                "60GHz",
                "MaxDeltaS:=",
                0.02,
                "UseMatrixConv:=",
                False,
                "MaximumPasses:=",
                8,
                "MinimumPasses:=",
                1,
                "MinimumConvergedPasses:=",
                1,
                "PercentRefinement:=",
                30,
                "IsEnabled:=",
                True,
            ],
        )
        analysis.EditFrequencySweep(
            "Setup1",
            "Sweep_YM51HD",
            [
                "NAME:Sweep_YM51HD",
                "IsEnabled:=",
                True,
                "RangeType:=",
                "LinearCount",
                "RangeStart:=",
                f"{F_START_GHZ}GHz",
                "RangeEnd:=",
                f"{F_STOP_GHZ}GHz",
                "RangeCount:=",
                F_POINTS,
                "Type:=",
                "Interpolating",
                "SaveFields:=",
                False,
                "SaveRadFields:=",
                False,
                "InterpTolerance:=",
                0.5,
                "InterpMaxSolns:=",
                250,
                "InterpMinSolns:=",
                0,
                "InterpMinSubranges:=",
                1,
                "ExtrapToDC:=",
                False,
                "InterpUseS:=",
                True,
                "InterpUsePortImped:=",
                False,
                "InterpUsePropConst:=",
                True,
                "UseDerivativeConvergence:=",
                False,
                "InterpDerivTolerance:=",
                0.2,
                "UseFullBasis:=",
                True,
                "EnforcePassivity:=",
                True,
                "PassivityErrorTolerance:=",
                0.0001,
                "EnforceCausality:=",
                False,
            ],
        )
        return "Setup1", "Sweep_YM51HD"
    except Exception:
        pass
    # Fallback for a project that somehow lacks MetaHawk's setup.
    setup = hfss.create_setup("Setup1")
    setup.props["Frequency"] = "60GHz"
    setup.props["MaximumPasses"] = 8
    setup.props["MinimumPasses"] = 1
    setup.props["MinimumConvergedPasses"] = 1
    setup.props["MaxDeltaS"] = 0.02
    setup.update()
    sweep = hfss.create_linear_count_sweep(
        setup=setup.name,
        unit="GHz",
        start_frequency=F_START_GHZ,
        stop_frequency=F_STOP_GHZ,
        num_of_freq_points=F_POINTS,
        name="Sweep_YM51HD",
        sweep_type="Interpolating",
        save_fields=False,
        save_rad_fields=False,
    )
    return setup.name, sweep.name


def _aedt_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _named_block(text: str, name: str) -> str:
    begin = f"$begin '{name}'"
    end = f"$end '{name}'"
    i0 = text.find(begin)
    if i0 < 0:
        return ""
    i1 = text.find(end, i0)
    if i1 < 0:
        return text[i0:]
    return text[i0 : i1 + len(end)]


def verify_metahawk_floquet_copy(project: Path) -> dict[str, Any]:
    """Verify that the generated AEDT kept MetaHawk's Floquet fixture.

    The resonator geometry and the requested 60 GHz setup are allowed to differ.
    The AirBox/lattice/Floquet/source convention must remain the copied
    MetaHawk v4 convention.
    """
    target = _aedt_text(project)
    template = _aedt_text(SOURCE_TEMPLATE)
    lattice_x = _named_block(target, "LatticeX")
    lattice_y = _named_block(target, "LatticeY")
    top = _named_block(target, "FloqPort_top")
    bot = _named_block(target, "FloqPort_bot")
    setup = _named_block(target, "Setup1")
    checks = {
        "solution_type_hfss_modal_network": "SolutionType='HFSS Modal Network'" in target,
        "airbox_preserved": "Name='AirBox'" in target or "AirBox" in target,
        "lattice_x_scan_angle": all(s in lattice_x for s in ("BoundType='Lattice Pair'", "PhaseDelay='UseScanAngle'", "Phi='ScanPhi'", "Theta='ScanTheta'")),
        "lattice_y_scan_angle": all(s in lattice_y for s in ("BoundType='Lattice Pair'", "PhaseDelay='UseScanAngle'", "Phi='ScanPhi'", "Theta='ScanTheta'")),
        "top_floquet_two_zpi_modes": all(s in top for s in ("BoundType='Floquet Port'", "NumModes=2", "CharImp='Zpi'", "PolarizationState='TE'", "PolarizationState='TM'", "DoDeembed=false")),
        "bottom_floquet_two_zpi_modes": all(s in bot for s in ("BoundType='Floquet Port'", "NumModes=2", "CharImp='Zpi'", "PolarizationState='TE'", "PolarizationState='TM'", "DoDeembed=false")),
        "source_top_mode1_only": all(
            s in target
            for s in (
                "SourceEntry(ID=6, Index=0, Terminal=false, Terminated=false, Magnitude='1W', Phase='0deg')",
                "SourceEntry(ID=6, Index=1, Terminal=false, Terminated=false, Magnitude='0W', Phase='0deg')",
                "SourceEntry(ID=7, Index=0, Terminal=false, Terminated=false, Magnitude='0W', Phase='0deg')",
                "SourceEntry(ID=7, Index=1, Terminal=false, Terminated=false, Magnitude='0W', Phase='0deg')",
            )
        ),
        "template_solver_controls_preserved": all(s in setup for s in ("SolveType='Single'", "MaxDeltaS=0.02", "BasisOrder=1", "MaxPass=10", "MinPass=1", "MinConvPass=1", "PerError=1", "PerRefine=30")),
        "sweep_type_preserved": all(s in setup for s in ("Type='Interpolating'", "InterpTolerance=0.5", "InterpMaxSolns=250", "InterpUseS=true", "InterpUsePropConst=true", "UseFullBasis=true", "EnforcePassivity=true")),
        "frequency_retargeted_to_60ghz": "Frequency='60GHz'" in setup,
        "sweep_retargeted_to_user_band": all(s in setup for s in ("RangeStart='58GHz'", "RangeEnd='63.5GHz'", "RangeCount=111")),
    }
    template_reference = {
        "template_solution_type": "SolutionType='HFSS Modal Network'" in template,
        "template_frequency": "77.5GHz",
        "template_sweep": "70-85GHz, 71 points",
        "copied_boundary_names": ["LatticeX", "LatticeY", "FloqPort_top", "FloqPort_bot"],
    }
    return {
        "source_template": str(SOURCE_TEMPLATE),
        "template_reference": template_reference,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def make_box(
    hfss: Hfss,
    name: str,
    origin: list[float],
    size: list[float],
    material: str,
    solve_inside: bool = True,
) -> str:
    obj = hfss.modeler.create_box(origin, size, name=name, material=material)
    if not obj:
        raise RuntimeError(f"Failed to create {name}")
    try:
        obj.solve_inside = solve_inside
    except Exception:
        pass
    return name


def add_support(hfss: Hfss, spec: ResonatorSpec) -> None:
    make_box(
        hfss,
        "pla_support",
        [-HALF_MM, -HALF_MM, 0.0],
        [SUPER_MM, SUPER_MM, spec.support_t_mm],
        "Bambu_PLA",
        solve_inside=True,
    )


def add_bar(
    hfss: Hfss,
    names: list[str],
    name: str,
    cx: float,
    cy: float,
    z: float,
    sx: float,
    sy: float,
    sz: float,
) -> None:
    full_name = f"{name}_{len(names)}"
    make_box(
        hfss,
        full_name,
        [cx - sx / 2.0, cy - sy / 2.0, z],
        [sx, sy, sz],
        "pec",
        solve_inside=False,
    )
    names.append(full_name)


def unite_if_possible(hfss: Hfss, names: list[str], final_name: str) -> None:
    if not names:
        return
    if len(names) == 1:
        try:
            hfss.modeler[names[0]].name = final_name
        except Exception:
            pass
        return
    try:
        hfss.modeler.unite(names)
        hfss.modeler[names[0]].name = final_name
    except Exception:
        # Keeping separate PEC bars is acceptable and easier to inspect.
        pass


def add_cutwire(hfss: Hfss, spec: ResonatorSpec) -> None:
    z = spec.support_t_mm
    length = float(spec.length_mm or 1.515)
    make_box(
        hfss,
        "res_cutwire",
        [-length / 2.0, -spec.width_mm / 2.0, z],
        [length, spec.width_mm, spec.conductor_t_mm],
        "pec",
        solve_inside=False,
    )


def add_cutwire_y(hfss: Hfss, spec: ResonatorSpec) -> None:
    z = spec.support_t_mm
    length = float(spec.length_mm or 1.570)
    make_box(
        hfss,
        "res_cutwire_y",
        [-spec.width_mm / 2.0, -length / 2.0, z],
        [spec.width_mm, length, spec.conductor_t_mm],
        "pec",
        solve_inside=False,
    )


def add_cutwire_pair_y(hfss: Hfss, spec: ResonatorSpec) -> None:
    z = spec.support_t_mm
    length1 = float(spec.length_mm or 1.600)
    length2 = float(spec.length2_mm or 1.500)
    sep = float(spec.separation_mm or 0.80)
    make_box(
        hfss,
        "res_cutwire_pair_y_1",
        [-sep / 2.0 - spec.width_mm / 2.0, -length1 / 2.0, z],
        [spec.width_mm, length1, spec.conductor_t_mm],
        "pec",
        solve_inside=False,
    )
    make_box(
        hfss,
        "res_cutwire_pair_y_2",
        [sep / 2.0 - spec.width_mm / 2.0, -length2 / 2.0, z],
        [spec.width_mm, length2, spec.conductor_t_mm],
        "pec",
        solve_inside=False,
    )


def add_srr(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer_x = float(spec.outer_x_mm or 2.265)
    outer_y = float(spec.outer_y_mm or 1.70)
    w = spec.width_mm
    g = spec.gap_mm
    z = spec.support_t_mm
    t = spec.conductor_t_mm
    names: list[str] = []
    add_bar(hfss, names, "res_srr", -outer_x / 2.0 + w / 2.0, 0.0, z, w, outer_y, t)
    add_bar(hfss, names, "res_srr", 0.0, outer_y / 2.0 - w / 2.0, z, outer_x, w, t)
    add_bar(hfss, names, "res_srr", 0.0, -outer_y / 2.0 + w / 2.0, z, outer_x, w, t)
    side_h = max(0.05, (outer_y - g) / 2.0)
    add_bar(hfss, names, "res_srr", outer_x / 2.0 - w / 2.0, g / 2.0 + side_h / 2.0, z, w, side_h, t)
    add_bar(hfss, names, "res_srr", outer_x / 2.0 - w / 2.0, -g / 2.0 - side_h / 2.0, z, w, side_h, t)
    unite_if_possible(hfss, names, "res_srr")


def add_planar_srr_layer(
    hfss: Hfss,
    names: list[str],
    name: str,
    outer_x: float,
    outer_y: float,
    w: float,
    g: float,
    z: float,
    t: float,
    gap_side: str,
    cx: float = 0.0,
    cy: float = 0.0,
) -> None:
    add_bar(hfss, names, name, cx, cy + outer_y / 2.0 - w / 2.0, z, outer_x, w, t)
    add_bar(hfss, names, name, cx, cy - outer_y / 2.0 + w / 2.0, z, outer_x, w, t)
    side_h = max(0.05, (outer_y - g) / 2.0)
    continuous_x = -outer_x / 2.0 + w / 2.0 if gap_side == "right" else outer_x / 2.0 - w / 2.0
    split_x = outer_x / 2.0 - w / 2.0 if gap_side == "right" else -outer_x / 2.0 + w / 2.0
    add_bar(hfss, names, name, cx + continuous_x, cy, z, w, outer_y, t)
    add_bar(hfss, names, name, cx + split_x, cy + g / 2.0 + side_h / 2.0, z, w, side_h, t)
    add_bar(hfss, names, name, cx + split_x, cy - g / 2.0 - side_h / 2.0, z, w, side_h, t)


def add_broadside_srr_pair(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer_x = float(spec.outer_x_mm or 1.80)
    outer_y = float(spec.outer_y_mm or 1.35)
    top_scale = float(spec.top_scale or 1.0)
    top_outer_x = outer_x * top_scale
    top_outer_y = outer_y * top_scale
    w = spec.width_mm
    g = spec.gap_mm
    g2 = float(spec.gap2_mm if spec.gap2_mm is not None else g)
    top_x_offset = float(spec.top_x_offset_mm)
    top_y_offset = float(spec.top_y_offset_mm)
    t = spec.conductor_t_mm
    sep = float(spec.separation_mm or 0.35)
    z1 = spec.support_t_mm
    z2 = z1 + t + sep
    names1: list[str] = []
    names2: list[str] = []
    add_planar_srr_layer(hfss, names1, "res_bc_srr_bot", outer_x, outer_y, w, g, z1, t, "right")
    add_planar_srr_layer(
        hfss,
        names2,
        "res_bc_srr_top",
        top_outer_x,
        top_outer_y,
        w,
        g2,
        z2,
        t,
        "left",
        top_x_offset,
        top_y_offset,
    )
    unite_if_possible(hfss, names1, "res_bc_srr_bot")
    unite_if_possible(hfss, names2, "res_bc_srr_top")


def add_srr_vloop(hfss: Hfss, spec: ResonatorSpec) -> None:
    # 3D printable rectangular SRR in the y-z plane. The loop normal is x,
    # so MetaHawk top mode 1 couples primarily through Hx instead of a broad
    # electric-sheet response.
    outer_y = float(spec.outer_y_mm or 2.265)
    outer_z = float(spec.outer_z_mm or 1.70)
    w = spec.width_mm
    g = spec.gap_mm
    depth_x = spec.conductor_t_mm
    zc = spec.support_t_mm + outer_z / 2.0
    y0 = -outer_y / 2.0
    y1 = outer_y / 2.0
    z0 = spec.support_t_mm
    z1 = spec.support_t_mm + outer_z
    names: list[str] = []
    add_bar(hfss, names, "res_srr_vloop", 0.0, y0 + w / 2.0, z0, depth_x, w, outer_z)
    add_bar(hfss, names, "res_srr_vloop", 0.0, 0.0, z1 - w / 2.0, depth_x, outer_y, w)
    add_bar(hfss, names, "res_srr_vloop", 0.0, 0.0, z0 + w / 2.0, depth_x, outer_y, w)
    upper_h = max(0.05, (outer_z - g) / 2.0)
    add_bar(
        hfss,
        names,
        "res_srr_vloop",
        0.0,
        y1 - w / 2.0,
        zc + g / 2.0,
        depth_x,
        w,
        upper_h,
    )
    add_bar(
        hfss,
        names,
        "res_srr_vloop",
        0.0,
        y1 - w / 2.0,
        zc - g / 2.0 - upper_h,
        depth_x,
        w,
        upper_h,
    )
    if spec.cap_len_mm:
        cap_len = min(float(spec.cap_len_mm), max(0.05, outer_y - 2.0 * w))
        cap_y = y1 - w - cap_len / 2.0
        add_bar(hfss, names, "res_srr_vloop", 0.0, cap_y, zc + g / 2.0, depth_x, cap_len, w)
        add_bar(hfss, names, "res_srr_vloop", 0.0, cap_y, zc - g / 2.0 - w, depth_x, cap_len, w)
    unite_if_possible(hfss, names, "res_srr_vloop")


def add_srr_vloop_doublegap(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer_y = float(spec.outer_y_mm or 1.85)
    outer_z = float(spec.outer_z_mm or 1.50)
    w = spec.width_mm
    g = spec.gap_mm
    depth_x = spec.conductor_t_mm
    zc = spec.support_t_mm + outer_z / 2.0
    y0 = -outer_y / 2.0
    y1 = outer_y / 2.0
    z0 = spec.support_t_mm
    z1 = spec.support_t_mm + outer_z
    side_h = max(0.05, (outer_z - g) / 2.0)
    names: list[str] = []
    add_bar(hfss, names, "res_srr_vloop_dgap", 0.0, 0.0, z1 - w / 2.0, depth_x, outer_y, w)
    add_bar(hfss, names, "res_srr_vloop_dgap", 0.0, 0.0, z0 + w / 2.0, depth_x, outer_y, w)
    for y_side in (y0 + w / 2.0, y1 - w / 2.0):
        add_bar(hfss, names, "res_srr_vloop_dgap", 0.0, y_side, zc + g / 2.0, depth_x, w, side_h)
        add_bar(hfss, names, "res_srr_vloop_dgap", 0.0, y_side, zc - g / 2.0 - side_h, depth_x, w, side_h)
    if spec.cap_len_mm:
        cap_len = min(float(spec.cap_len_mm), max(0.05, outer_y / 2.0 - w))
        right_cap_y = y1 - w - cap_len / 2.0
        left_cap_y = y0 + w + cap_len / 2.0
        for cap_y in (left_cap_y, right_cap_y):
            add_bar(hfss, names, "res_srr_vloop_dgap", 0.0, cap_y, zc + g / 2.0, depth_x, cap_len, w)
            add_bar(hfss, names, "res_srr_vloop_dgap", 0.0, cap_y, zc - g / 2.0 - w, depth_x, cap_len, w)
    unite_if_possible(hfss, names, "res_srr_vloop_dgap")


def add_srr_xzloop(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer_x = float(spec.outer_x_mm or 1.85)
    outer_z = float(spec.outer_z_mm or 1.50)
    w = spec.width_mm
    g = spec.gap_mm
    depth_y = spec.conductor_t_mm
    zc = spec.support_t_mm + outer_z / 2.0
    x0 = -outer_x / 2.0
    x1 = outer_x / 2.0
    z0 = spec.support_t_mm
    z1 = spec.support_t_mm + outer_z
    names: list[str] = []
    add_bar(hfss, names, "res_srr_xzloop", x0 + w / 2.0, 0.0, z0, w, depth_y, outer_z)
    add_bar(hfss, names, "res_srr_xzloop", 0.0, 0.0, z1 - w / 2.0, outer_x, depth_y, w)
    add_bar(hfss, names, "res_srr_xzloop", 0.0, 0.0, z0 + w / 2.0, outer_x, depth_y, w)
    side_h = max(0.05, (outer_z - g) / 2.0)
    add_bar(hfss, names, "res_srr_xzloop", x1 - w / 2.0, 0.0, zc + g / 2.0, w, depth_y, side_h)
    add_bar(hfss, names, "res_srr_xzloop", x1 - w / 2.0, 0.0, zc - g / 2.0 - side_h, w, depth_y, side_h)
    if spec.cap_len_mm:
        cap_len = min(float(spec.cap_len_mm), max(0.05, outer_x - 2.0 * w))
        cap_x = x1 - w - cap_len / 2.0
        add_bar(hfss, names, "res_srr_xzloop", cap_x, 0.0, zc + g / 2.0, cap_len, depth_y, w)
        add_bar(hfss, names, "res_srr_xzloop", cap_x, 0.0, zc - g / 2.0 - w, cap_len, depth_y, w)
    unite_if_possible(hfss, names, "res_srr_xzloop")


def add_srr_xzloop_coupled_ywire(hfss: Hfss, spec: ResonatorSpec) -> None:
    add_srr_xzloop(hfss, spec)
    x_offset = float(spec.separation_mm or 1.10)
    y_len = float(spec.length_mm or 1.20)
    z = spec.support_t_mm
    make_box(
        hfss,
        "res_bright_ywire",
        [x_offset - spec.width_mm / 2.0, -y_len / 2.0, z],
        [spec.width_mm, y_len, spec.conductor_t_mm],
        "pec",
        solve_inside=False,
    )


def add_srr_xzloop_gap_ywire(hfss: Hfss, spec: ResonatorSpec) -> None:
    add_srr_xzloop(hfss, spec)
    x_offset = float(spec.separation_mm or 1.00)
    y_len = float(spec.length_mm or 1.20)
    outer_z = float(spec.outer_z_mm or 1.50)
    z_t = min(0.20, spec.conductor_t_mm)
    z = spec.support_t_mm + outer_z / 2.0 - z_t / 2.0
    make_box(
        hfss,
        "res_gap_ywire",
        [x_offset - spec.width_mm / 2.0, -y_len / 2.0, z],
        [spec.width_mm, y_len, z_t],
        "pec",
        solve_inside=False,
    )


def add_toroid(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer_x = float(spec.outer_x_mm or 2.30)
    outer_y = float(spec.outer_y_mm or 1.65)
    w = spec.width_mm
    z = spec.support_t_mm
    t = spec.conductor_t_mm
    names: list[str] = []
    add_bar(hfss, names, "res_toroid", -outer_x / 2.0 + w / 2.0, 0.0, z, w, outer_y, t)
    add_bar(hfss, names, "res_toroid", outer_x / 2.0 - w / 2.0, 0.0, z, w, outer_y, t)
    add_bar(hfss, names, "res_toroid", 0.0, outer_y / 2.0 - w / 2.0, z, outer_x, w, t)
    add_bar(hfss, names, "res_toroid", 0.0, -outer_y / 2.0 + w / 2.0, z, outer_x, w, t)
    inner_h = max(0.10, outer_y - 2.6 * w)
    sep = max(w * 1.6, outer_x * 0.32)
    add_bar(hfss, names, "res_toroid", -sep / 2.0, 0.0, z, w, inner_h, t)
    add_bar(hfss, names, "res_toroid", sep / 2.0, 0.0, z, w, inner_h, t)
    add_bar(hfss, names, "res_toroid", 0.0, 0.0, z, sep + w, w, t)
    unite_if_possible(hfss, names, "res_toroid")


def add_toroid_vloop(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer_y = float(spec.outer_y_mm or 2.30)
    outer_z = float(spec.outer_z_mm or 1.65)
    w = spec.width_mm
    depth_x = spec.conductor_t_mm
    zc = spec.support_t_mm + outer_z / 2.0
    y0 = -outer_y / 2.0
    y1 = outer_y / 2.0
    z0 = spec.support_t_mm
    z1 = spec.support_t_mm + outer_z
    names: list[str] = []
    add_bar(hfss, names, "res_toroid_vloop", 0.0, y0 + w / 2.0, z0, depth_x, w, outer_z)
    add_bar(hfss, names, "res_toroid_vloop", 0.0, y1 - w / 2.0, z0, depth_x, w, outer_z)
    add_bar(hfss, names, "res_toroid_vloop", 0.0, 0.0, z1 - w / 2.0, depth_x, outer_y, w)
    add_bar(hfss, names, "res_toroid_vloop", 0.0, 0.0, z0 + w / 2.0, depth_x, outer_y, w)
    inner_h = max(0.10, outer_z - 2.6 * w)
    sep = max(w * 1.6, outer_y * 0.32)
    add_bar(hfss, names, "res_toroid_vloop", 0.0, -sep / 2.0, zc - inner_h / 2.0, depth_x, w, inner_h)
    add_bar(hfss, names, "res_toroid_vloop", 0.0, sep / 2.0, zc - inner_h / 2.0, depth_x, w, inner_h)
    add_bar(hfss, names, "res_toroid_vloop", 0.0, 0.0, zc - w / 2.0, depth_x, sep + w, w)
    unite_if_possible(hfss, names, "res_toroid_vloop")


def add_floating_helix_fano(hfss: Hfss, spec: ResonatorSpec) -> None:
    radius = float(spec.helix_radius_mm or 0.40)
    turns = float(spec.helix_turns or 1.00)
    height = float(spec.helix_height_mm or 1.50)
    trace = spec.width_mm
    cap = float(spec.cap_size_mm)
    coupler_gap = float(spec.coupler_gap_mm)
    coupler_len = float(spec.coupler_len_mm)
    z_center0 = spec.support_t_mm + trace / 2.0
    theta_end = 2.0 * math.pi * turns
    point_count = max(24, int(math.ceil(turns * 56)))
    points: list[list[str]] = []
    for idx in range(point_count + 1):
        u = idx / point_count
        theta = theta_end * u
        points.append(
            [
                mm(radius * math.cos(theta)),
                mm(radius * math.sin(theta)),
                mm(z_center0 + height * u),
            ]
        )
    helix = hfss.modeler.create_polyline(
        points=points,
        segment_type="Line",
        cover_surface=False,
        close_surface=False,
        name="res_fhx_helix",
        material="pec",
        xsection_type="Circle",
        xsection_width=mm(trace),
        xsection_num_seg=12,
        xsection_bend_type="Curved",
    )
    if helix in (None, False):
        raise RuntimeError(f"Failed to create floating helix {spec.name}")
    try:
        helix.color = (230, 90, 40)
        helix.transparency = 0.03
        helix.solve_inside = False
    except Exception:
        pass

    ex = radius * math.cos(theta_end)
    ey = radius * math.sin(theta_end)
    ez = z_center0 + height
    names = ["res_fhx_helix"]
    if cap > 0:
        make_box(
            hfss,
            "res_fhx_top_cap",
            [ex - cap / 2.0, ey - cap / 2.0, ez - spec.conductor_t_mm / 2.0],
            [cap, cap, spec.conductor_t_mm],
            "pec",
            solve_inside=False,
        )
        names.append("res_fhx_top_cap")

    if coupler_len > 0:
        coupler_x = radius + coupler_gap + trace
        make_box(
            hfss,
            "res_fhx_weak_y_coupler",
            [coupler_x - trace / 2.0, -coupler_len / 2.0, spec.support_t_mm],
            [trace, coupler_len, trace],
            "pec",
            solve_inside=False,
        )
        names.append("res_fhx_weak_y_coupler")

    # Printable open carrier: the helix sits on the bottom PLA slab and is
    # surrounded by four corner posts without shorting or burying the conductor.
    carrier_h = height + trace
    half = spec.carrier_xy_mm / 2.0
    post = spec.carrier_wall_mm
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x0 = half - post if sx > 0 else -half
            y0 = half - post if sy > 0 else -half
            make_box(
                hfss,
                f"pla_fhx_corner_post_{'p' if sx > 0 else 'n'}x_{'p' if sy > 0 else 'n'}y",
                [x0, y0, spec.support_t_mm],
                [post, post, carrier_h],
                "Bambu_PLA",
                solve_inside=True,
            )

    unite_if_possible(hfss, names, "res_floating_helix_fano")


def add_floating_helix_y_fano(hfss: Hfss, spec: ResonatorSpec) -> None:
    radius = float(spec.helix_radius_mm or 0.30)
    turns = float(spec.helix_turns or 0.50)
    axis_len = float(spec.helix_height_mm or 1.20)
    trace = spec.width_mm
    cap = float(spec.cap_size_mm)
    y0 = -axis_len / 2.0
    zc = spec.support_t_mm + radius + trace / 2.0
    theta_end = 2.0 * math.pi * turns
    point_count = max(28, int(math.ceil(max(turns, 0.50) * 72)))
    points: list[list[str]] = []
    for idx in range(point_count + 1):
        u = idx / point_count
        theta = theta_end * u
        points.append(
            [
                mm(radius * math.cos(theta)),
                mm(y0 + axis_len * u),
                mm(zc + radius * math.sin(theta)),
            ]
        )
    helix = hfss.modeler.create_polyline(
        points=points,
        segment_type="Line",
        cover_surface=False,
        close_surface=False,
        name="res_fhy_helix",
        material="pec",
        xsection_type="Circle",
        xsection_width=mm(trace),
        xsection_num_seg=12,
        xsection_bend_type="Curved",
    )
    if helix in (None, False):
        raise RuntimeError(f"Failed to create lying floating helix {spec.name}")
    try:
        helix.color = (230, 90, 40)
        helix.transparency = 0.03
        helix.solve_inside = False
    except Exception:
        pass

    names = ["res_fhy_helix"]
    if cap > 0:
        start = [radius, y0, zc]
        end = [radius * math.cos(theta_end), y0 + axis_len, zc + radius * math.sin(theta_end)]
        for label, point in (("start", start), ("end", end)):
            make_box(
                hfss,
                f"res_fhy_{label}_cap",
                [point[0] - cap / 2.0, point[1] - trace / 2.0, point[2] - cap / 2.0],
                [cap, trace, cap],
                "pec",
                solve_inside=False,
            )
            names.append(f"res_fhy_{label}_cap")

    # Open PLA cage: enough material for slicer anchoring without burying the
    # resonant conductor in a dielectric block or shorting it to a support.
    carrier_h = 2.0 * radius + trace
    half_x = spec.carrier_xy_mm / 2.0
    half_y = max(axis_len / 2.0 + trace, 0.95)
    post = spec.carrier_wall_mm
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x0 = half_x - post if sx > 0 else -half_x
            y_post = half_y - post if sy > 0 else -half_y
            make_box(
                hfss,
                f"pla_fhy_corner_post_{'p' if sx > 0 else 'n'}x_{'p' if sy > 0 else 'n'}y",
                [x0, y_post, spec.support_t_mm],
                [post, post, carrier_h],
                "Bambu_PLA",
                solve_inside=True,
            )

    unite_if_possible(hfss, names, "res_floating_helix_y_fano")


def add_spiral_helix_fss(hfss: Hfss, spec: ResonatorSpec) -> None:
    outer = float(spec.helix_radius_mm or 1.20)
    inner = float(spec.cap_size_mm or 0.25)
    turns = float(spec.helix_turns or 1.00)
    z_rise = float(spec.helix_height_mm or 0.20)
    trace = spec.width_mm
    z0 = spec.support_t_mm + trace / 2.0
    theta_end = 2.0 * math.pi * turns
    point_count = max(56, int(math.ceil(max(turns, 0.75) * 96)))
    points: list[list[str]] = []
    for idx in range(point_count + 1):
        u = idx / point_count
        theta = theta_end * u
        radius = inner + (outer - inner) * u
        points.append(
            [
                mm(radius * math.cos(theta)),
                mm(radius * math.sin(theta)),
                mm(z0 + z_rise * u),
            ]
        )
    spiral = hfss.modeler.create_polyline(
        points=points,
        segment_type="Line",
        cover_surface=False,
        close_surface=False,
        name="res_sphelix_trace",
        material="pec",
        xsection_type="Circle",
        xsection_width=mm(trace),
        xsection_num_seg=12,
        xsection_bend_type="Curved",
    )
    if spiral in (None, False):
        raise RuntimeError(f"Failed to create spiral helix {spec.name}")
    try:
        spiral.color = (230, 90, 40)
        spiral.transparency = 0.03
        spiral.solve_inside = False
    except Exception:
        pass

    names = ["res_sphelix_trace"]
    end_points = [
        [inner, 0.0, z0],
        [outer * math.cos(theta_end), outer * math.sin(theta_end), z0 + z_rise],
    ]
    for idx, point in enumerate(end_points):
        make_box(
            hfss,
            f"res_sphelix_endcap_{idx}",
            [point[0] - trace / 2.0, point[1] - trace / 2.0, point[2] - spec.conductor_t_mm / 2.0],
            [trace, trace, spec.conductor_t_mm],
            "pec",
            solve_inside=False,
        )
        names.append(f"res_sphelix_endcap_{idx}")

    # Corner posts keep the spiral printable as a two-material insert while
    # leaving the resonant trace mostly air-loaded for higher Q.
    half = spec.carrier_xy_mm / 2.0
    post = spec.carrier_wall_mm
    carrier_h = z_rise + trace
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x0 = half - post if sx > 0 else -half
            y0p = half - post if sy > 0 else -half
            make_box(
                hfss,
                f"pla_sphelix_corner_post_{'p' if sx > 0 else 'n'}x_{'p' if sy > 0 else 'n'}y",
                [x0, y0p, spec.support_t_mm],
                [post, post, carrier_h],
                "Bambu_PLA",
                solve_inside=True,
            )

    unite_if_possible(hfss, names, "res_spiral_helix_fss")


def add_box_helix_y(hfss: Hfss, spec: ResonatorSpec) -> None:
    w = spec.width_mm
    t = spec.conductor_t_mm
    names: list[str] = []
    add_box_helix_y_trace(
        hfss,
        names,
        "res_boxhelix_y",
        float(spec.length_mm or 1.60),
        float(spec.outer_x_mm or 0.90),
        float(spec.outer_z_mm or 0.50),
        w,
        t,
        spec.support_t_mm,
        0.0,
        0.0,
        False,
    )

    half = spec.carrier_xy_mm / 2.0
    post = spec.carrier_wall_mm
    carrier_h = float(spec.outer_z_mm or 0.50) + t
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x0p = half - post if sx > 0 else -half
            y0p = half - post if sy > 0 else -half
            make_box(
                hfss,
                f"pla_boxhelix_corner_post_{'p' if sx > 0 else 'n'}x_{'p' if sy > 0 else 'n'}y",
                [x0p, y0p, spec.support_t_mm],
                [post, post, carrier_h],
                "Bambu_PLA",
                solve_inside=True,
            )

    unite_if_possible(hfss, names, "res_box_helix_y")


def add_box_helix_y_trace(
    hfss: Hfss,
    names: list[str],
    prefix: str,
    length: float,
    x_span: float,
    z_rise: float,
    w: float,
    t: float,
    support_t: float,
    cx: float,
    cy: float,
    mirror: bool,
) -> None:
    xoff = max(w / 2.0, (x_span - w) / 2.0)
    if mirror:
        xoff = -xoff
    y0 = -length / 2.0
    seg = length / 3.0
    z0 = support_t
    z1 = z0 + z_rise / 2.0
    z2 = z0 + z_rise

    x_left = cx - xoff
    x_right = cx + xoff
    x_mid = cx
    x_bar_len = abs(2.0 * xoff) + w
    add_bar(hfss, names, prefix, x_left, cy + y0 + seg / 2.0, z0, w, seg, t)
    add_bar(hfss, names, prefix, x_mid, cy + y0 + seg, z0, x_bar_len, w, t)
    add_bar(hfss, names, prefix, x_right, cy + y0 + seg, z0, w, w, z1 - z0 + t)
    add_bar(hfss, names, prefix, x_right, cy + y0 + 1.5 * seg, z1, w, seg, t)
    add_bar(hfss, names, prefix, x_mid, cy + y0 + 2.0 * seg, z1, x_bar_len, w, t)
    add_bar(hfss, names, prefix, x_left, cy + y0 + 2.0 * seg, z1, w, w, z2 - z1 + t)
    add_bar(hfss, names, prefix, x_left, cy + y0 + 2.5 * seg, z2, w, seg, t)


def add_box_helix_pair_y(hfss: Hfss, spec: ResonatorSpec) -> None:
    w = spec.width_mm
    t = spec.conductor_t_mm
    x_span = float(spec.outer_x_mm or 0.90)
    z_rise = float(spec.outer_z_mm or 0.50)
    sep = float(spec.separation_mm or 1.30)
    names: list[str] = []
    add_box_helix_y_trace(
        hfss,
        names,
        "res_boxhelix_pair_a",
        float(spec.length_mm or 1.50),
        x_span,
        z_rise,
        w,
        t,
        spec.support_t_mm,
        -sep / 2.0,
        0.0,
        False,
    )
    add_box_helix_y_trace(
        hfss,
        names,
        "res_boxhelix_pair_b",
        float(spec.length2_mm or 1.63),
        x_span,
        z_rise,
        w,
        t,
        spec.support_t_mm,
        sep / 2.0,
        0.0,
        True,
    )

    half = spec.carrier_xy_mm / 2.0
    post = spec.carrier_wall_mm
    carrier_h = z_rise + t
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            x0p = half - post if sx > 0 else -half
            y0p = half - post if sy > 0 else -half
            make_box(
                hfss,
                f"pla_boxhelix_corner_post_{'p' if sx > 0 else 'n'}x_{'p' if sy > 0 else 'n'}y",
                [x0p, y0p, spec.support_t_mm],
                [post, post, carrier_h],
                "Bambu_PLA",
                solve_inside=True,
            )

    unite_if_possible(hfss, names, "res_box_helix_pair_y")


def add_resonator(hfss: Hfss, spec: ResonatorSpec) -> None:
    add_support(hfss, spec)
    if spec.family == "cutwire":
        add_cutwire(hfss, spec)
    elif spec.family == "cutwire_y":
        add_cutwire_y(hfss, spec)
    elif spec.family == "cutwire_pair_y":
        add_cutwire_pair_y(hfss, spec)
    elif spec.family == "srr":
        add_srr(hfss, spec)
    elif spec.family == "broadside_srr_pair":
        add_broadside_srr_pair(hfss, spec)
    elif spec.family == "srr_vloop":
        add_srr_vloop(hfss, spec)
    elif spec.family == "srr_vloop_doublegap":
        add_srr_vloop_doublegap(hfss, spec)
    elif spec.family == "srr_xzloop":
        add_srr_xzloop(hfss, spec)
    elif spec.family == "srr_xzloop_coupled_ywire":
        add_srr_xzloop_coupled_ywire(hfss, spec)
    elif spec.family == "srr_xzloop_gap_ywire":
        add_srr_xzloop_gap_ywire(hfss, spec)
    elif spec.family == "toroid":
        add_toroid(hfss, spec)
    elif spec.family == "toroid_vloop":
        add_toroid_vloop(hfss, spec)
    elif spec.family == "floating_helix_fano":
        add_floating_helix_fano(hfss, spec)
    elif spec.family == "floating_helix_y_fano":
        add_floating_helix_y_fano(hfss, spec)
    elif spec.family == "spiral_helix_fss":
        add_spiral_helix_fss(hfss, spec)
    elif spec.family == "box_helix_y":
        add_box_helix_y(hfss, spec)
    elif spec.family == "box_helix_pair_y":
        add_box_helix_pair_y(hfss, spec)
    else:
        raise ValueError(f"Unsupported family {spec.family}")


def resonator_z_extent(spec: ResonatorSpec) -> list[float]:
    z0 = spec.support_t_mm
    if spec.family == "broadside_srr_pair":
        z1 = z0 + 2.0 * spec.conductor_t_mm + float(spec.separation_mm or 0.35)
    elif spec.family in {"srr_vloop", "srr_vloop_doublegap", "srr_xzloop", "srr_xzloop_coupled_ywire", "srr_xzloop_gap_ywire", "toroid_vloop"}:
        z1 = z0 + float(spec.outer_z_mm or 0.0)
    elif spec.family == "floating_helix_fano":
        z1 = z0 + float(spec.helix_height_mm or 1.50) + spec.width_mm
    elif spec.family == "floating_helix_y_fano":
        z1 = z0 + 2.0 * float(spec.helix_radius_mm or 0.30) + spec.width_mm
    elif spec.family == "spiral_helix_fss":
        z1 = z0 + float(spec.helix_height_mm or 0.20) + spec.width_mm
    elif spec.family == "box_helix_y":
        z1 = z0 + float(spec.outer_z_mm or 0.50) + spec.conductor_t_mm
    elif spec.family == "box_helix_pair_y":
        z1 = z0 + float(spec.outer_z_mm or 0.50) + spec.conductor_t_mm
    else:
        z1 = z0 + spec.conductor_t_mm
    return [round(z0, 6), round(z1, 6)]


def layer_manifest(spec: ResonatorSpec) -> list[dict[str, Any]]:
    return [
        {"name": "AirBox", "material": "vacuum", "source": "preserved from MetaHawk template"},
        {"name": "pla_support", "z_mm": [0.0, spec.support_t_mm], "material": "Bambu_PLA"},
        {
            "name": f"res_{spec.family}",
            "z_mm": resonator_z_extent(spec),
            "material": "pec",
        },
    ]


def db_to_power(db_value: float) -> float:
    return 10.0 ** (db_value / 10.0)


def power_to_db(power_value: float) -> float:
    if power_value <= 0:
        return -999.0
    return 10.0 * math.log10(power_value)


def extract_full_matrix(hfss: Hfss, setup_name: str, sweep_name: str) -> list[dict[str, float]]:
    ports = {"t": "FloqPort_top", "b": "FloqPort_bot"}
    expressions: dict[str, str] = {}
    for rx_key, rx_port in ports.items():
        for rx_mode in (1, 2):
            for tx_key, tx_port in ports.items():
                for tx_mode in (1, 2):
                    key = f"s_{rx_key}{rx_mode}_{tx_key}{tx_mode}_db"
                    expressions[key] = f"dB(S({rx_port}:{rx_mode},{tx_port}:{tx_mode}))"
    data: dict[str, list[float]] = {}
    freqs: list[float] | None = None
    for key, expr in expressions.items():
        sd = hfss.post.get_solution_data(
            expressions=[expr],
            setup_sweep_name=f"{setup_name} : {sweep_name}",
            domain="Sweep",
            primary_sweep_variable="Freq",
            report_category="Modal Solution Data",
        )
        if sd in (None, False):
            raise RuntimeError(f"No data for {expr}")
        if freqs is None:
            freqs = [float(v) for v in sd.primary_sweep_values]
        data[key] = [float(v) for v in sd.data_real(expr)]
    rows: list[dict[str, float]] = []
    for idx, freq in enumerate(freqs or []):
        row = {"freq_ghz": float(freq)}
        for key, values in data.items():
            row[key] = values[idx]
        for tx_mode in (1, 2):
            refl = db_to_power(row[f"s_t1_t{tx_mode}_db"]) + db_to_power(row[f"s_t2_t{tx_mode}_db"])
            trans = db_to_power(row[f"s_b1_t{tx_mode}_db"]) + db_to_power(row[f"s_b2_t{tx_mode}_db"])
            row[f"refl_from_top{tx_mode}_db"] = power_to_db(refl)
            row[f"trans_from_top{tx_mode}_db"] = power_to_db(trans)
        row["best_power_trans_db"] = min(row["trans_from_top1_db"], row["trans_from_top2_db"])
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def score_rows(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {}
    score_key = "trans_from_top1_db"
    at60 = min(rows, key=lambda row: abs(row["freq_ghz"] - 60.0))
    left = [row for row in rows if 58.0 <= row["freq_ghz"] <= 59.5]
    right = [row for row in rows if 60.5 <= row["freq_ghz"] <= 63.5]
    notch = min(rows, key=lambda row: row[score_key])
    left_worst = min((row[score_key] for row in left), default=None)
    right_worst = min((row[score_key] for row in right), default=None)
    passes = (
        abs(notch["freq_ghz"] - 60.0) <= 0.10
        and at60[score_key] <= -10.0
        and left_worst is not None
        and right_worst is not None
        and left_worst >= -1.0
        and right_worst >= -1.0
    )
    return {
        "scored_quantity": score_key,
        "s21_db_at_60": at60[score_key],
        "notch_freq_ghz": notch["freq_ghz"],
        "notch_s21_db": notch[score_key],
        "left_passband_worst_db": left_worst,
        "right_passband_worst_db": right_worst,
        "passes_user_gate": passes,
    }


def plot_results(output_png: Path, solved: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for item in solved:
        rows = item.get("rows") or []
        if not rows:
            continue
        ax.plot(
            [row["freq_ghz"] for row in rows],
            [row["trans_from_top1_db"] for row in rows],
            label=item["spec"]["name"],
        )
    ax.axvline(60.0, color="black", lw=0.9, ls=":")
    ax.axhline(-10.0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax.axhline(-1.0, color="green", lw=0.8, ls="--", alpha=0.5)
    ax.axvspan(58.0, 59.5, color="green", alpha=0.05)
    ax.axvspan(60.5, 63.5, color="green", alpha=0.05)
    ax.set_xlim(58.0, 63.5)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Top mode 1 -> bottom transmitted power (dB)")
    ax.set_title("MetaHawk-template Floquet resonator gate")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    data_protocol.save_figure(fig, output_png, dpi=180)


def build_one(spec: ResonatorSpec, output_dir: Path, solve: bool, cores: int, non_graphical: bool) -> dict[str, Any]:
    project = output_dir / f"{spec.name}.aedt"
    clone_template(project)
    hfss = Hfss(
        project=str(project),
        design=TEMPLATE_DESIGN,
        version=HFSS_VERSION,
        solution_type="Modal",
        new_desktop=True,
        non_graphical=non_graphical,
        close_on_exit=False,
        remove_lock=True,
    )
    rows: list[dict[str, float]] = []
    try:
        hfss.modeler.model_units = "mm"
        set_materials(hfss)
        configure_variables(hfss)
        delete_template_geometry(hfss)
        add_resonator(hfss, spec)
        setup_name, sweep_name = configure_setup(hfss)
        hfss.save_project(str(project))
        result: dict[str, Any] = {
            "project": str(project),
            "source_template": str(SOURCE_TEMPLATE),
            "template_design": TEMPLATE_DESIGN,
            "preserved_template_settings": [
                "AirBox geometry",
                "LatticeX/LatticeY on AirBox side faces",
                "FloqPort_top/FloqPort_bot with two modes",
                "ScanTheta/ScanPhi scan-angle variables",
                "Floquet Zpi characteristic impedance",
                "source convention copied from template project",
            ],
            "changed_settings": {
                "frequency": "60GHz",
                "sweep": f"{F_START_GHZ}-{F_STOP_GHZ}GHz, {F_POINTS} linear-count interpolating points",
                "internal_geometry": "MetaHawk AMC objects removed; capsule resonator inserted",
            },
            "metahawk_floquet_verification": verify_metahawk_floquet_copy(project),
            "spec": asdict(spec),
            "layers": layer_manifest(spec),
        }
        if solve:
            t0 = time.time()
            ok = bool(hfss.analyze_setup(setup_name, cores=cores, blocking=True))
            result["solve_ok"] = ok
            result["solve_elapsed_s"] = time.time() - t0
            if not ok:
                result["error"] = f"HFSS solve failed for {spec.name}"
                return result
            rows = extract_full_matrix(hfss, setup_name, sweep_name)
            csv_path = project.with_name(f"{project.stem}_sparams.csv")
            write_csv(csv_path, rows)
            result["csv"] = str(csv_path)
            result["metrics"] = score_rows(rows)
            result["rows"] = rows
            hfss.save_project(str(project))
        manifest = project.with_name(f"{project.stem}_manifest.yaml")
        data_protocol.write_record(manifest, {k: v for k, v in result.items() if k != "rows"})
        return result
    finally:
        try:
            hfss.save_project(str(project))
        except Exception:
            pass
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--designs", nargs="+", choices=sorted(SPECS), default=["srr", "cutwire", "toroid"])
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--gui", action="store_true", help="Show AEDT GUI instead of running non-graphical.")
    return parser.parse_args()


def main() -> None:
    global SOURCE_TEMPLATE
    args = parse_args()
    SOURCE_TEMPLATE = args.template.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    solved = []
    for key in args.designs:
        print(f"[build] {key}")
        solved.append(build_one(SPECS[key], args.output_dir, args.solve, args.cores, non_graphical=not args.gui))
    summary = args.output_dir / "metahawk_template_resonator_floquet_summary.yaml"
    data_protocol.write_progress(summary, [{k: v for k, v in item.items() if k != "rows"} for item in solved])
    if args.solve:
        plot_results(args.output_dir / "metahawk_template_resonator_floquet_sparams.png", solved)
    print(data_protocol.document({"summary": str(summary), "projects": [item["project"] for item in solved]}))


if __name__ == "__main__":
    main()
