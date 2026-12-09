"""Analytic layered-media forward model for 60 GHz capsule resonator tags.

Normal-incidence transfer-matrix (ABCD) propagation through a planar
dielectric stack embedded in free space, producing complex S11/S21 over a
frequency vector. Layered-media propagation is an exact solution of Maxwell's
equations, so this testbed is physics-true while being fast enough for
design-space search and Monte-Carlo estimator studies.

Scope note: the physical capsule tags include conductive PLA walls (PEC with
resonant apertures) that a 1D stack cannot represent; this model captures the
through/reflection dielectric path (skin + shell + fill + shell) that carries
the fill-permittivity information. Full-wave confirmation of demo conclusions
uses the actual HFSS designs in capsule_resonator_hfss/.

Time convention: exp(+j*omega*t); lossy layers use eps_c = eps_r*(1 - j*tan_d).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

C0 = 299792458.0
ETA0 = 376.730313668

# Fixed capsule geometry from capsule_resonator_hfss/README.md
CAPSULE_FILL_T = 2.00e-3
CAPSULE_SHELL_T = 0.10e-3
PLA_SKIN = (2.57, 0.015, 0.20e-3)      # Bambu PLA skin (eps_r, tan_d, m)
CAPSULE_SHELL = (3.0, 0.05, CAPSULE_SHELL_T)  # gelatin-class shell default


@dataclass(frozen=True)
class Layer:
    """One homogeneous dielectric layer at normal incidence."""

    eps_r: float
    tan_d: float
    thickness_m: float


def stack_sparams(layers: Sequence[Layer], freq_hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Complex (S11, S21) of a free-space-embedded planar stack.

    Reference impedance is free space on both sides. Returns arrays shaped
    like ``freq_hz``.
    """
    freq_hz = np.asarray(freq_hz, dtype=float)
    k0 = 2.0 * np.pi * freq_hz / C0

    # Running ABCD product, initialised to identity at every frequency.
    a = np.ones_like(freq_hz, dtype=complex)
    b = np.zeros_like(a)
    c = np.zeros_like(a)
    d = np.ones_like(a)

    for layer in layers:
        eps_c = layer.eps_r * (1.0 - 1j * layer.tan_d)
        n = np.sqrt(eps_c)          # Re>0, Im<=0 on principal branch
        kd = k0 * n * layer.thickness_m
        z = ETA0 / n
        cos_kd = np.cos(kd)
        sin_kd = np.sin(kd)
        la = cos_kd
        lb = 1j * z * sin_kd
        lc = 1j * sin_kd / z
        ld = cos_kd
        a, b, c, d = (
            a * la + b * lc,
            a * lb + b * ld,
            c * la + d * lc,
            c * lb + d * ld,
        )

    denom = a + b / ETA0 + c * ETA0 + d
    s11 = (a + b / ETA0 - c * ETA0 - d) / denom
    s21 = 2.0 / denom
    return s11, s21


def capsule_stack(
    design: Dict,
    *,
    fill_epsr: float,
    fill_tand: float,
    freq_hz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """S-parameters of a capsule tag design around the fixed capsule geometry.

    ``design`` provides the tag's designable dielectric layers as
    ``front_layers`` / ``back_layers`` lists of ``(eps_r, tan_d, thickness_m)``
    tuples, ordered from the radar side inward. The fixed part of the stack —
    PLA skin, capsule shell, fill under test, capsule shell — sits between
    them. Optional keys ``skin`` and ``shell`` override the defaults.
    """
    skin = design.get("skin", PLA_SKIN)
    shell = design.get("shell", CAPSULE_SHELL)

    layers: List[Layer] = []
    for spec in design.get("front_layers", []):
        layers.append(Layer(*spec))
    layers.append(Layer(*skin))
    layers.append(Layer(*shell))
    layers.append(Layer(fill_epsr, fill_tand, CAPSULE_FILL_T))
    layers.append(Layer(*shell))
    for spec in design.get("back_layers", []):
        layers.append(Layer(*spec))

    return stack_sparams(layers, np.asarray(freq_hz, dtype=float))
