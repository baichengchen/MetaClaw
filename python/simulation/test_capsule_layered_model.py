"""Tests for the analytic layered-media capsule forward model.

The model computes normal-incidence S11/S21 through a planar dielectric stack
embedded in free space — the through/reflection physics of the 60 GHz capsule
resonator measurement described in capsule_resonator_hfss/README.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from capsule_layered_model import Layer, stack_sparams, capsule_stack


F_55_70 = np.linspace(55e9, 70e9, 151)


def test_empty_stack_is_transparent():
    """No layers: S21 == 1, S11 == 0 at every frequency."""
    s11, s21 = stack_sparams([], F_55_70)
    assert np.allclose(s21, 1.0, atol=1e-12)
    assert np.allclose(s11, 0.0, atol=1e-12)


def test_lossless_slab_conserves_energy():
    """Lossless dielectric slab: |S11|^2 + |S21|^2 == 1 across the band."""
    slab = [Layer(eps_r=4.0, tan_d=0.0, thickness_m=1.0e-3)]
    s11, s21 = stack_sparams(slab, F_55_70)
    power = np.abs(s11) ** 2 + np.abs(s21) ** 2
    assert np.allclose(power, 1.0, atol=1e-10)


def test_half_wave_slab_is_reflectionless():
    """A slab exactly lambda_d/2 thick at f0 has S11 == 0 at f0."""
    eps = 6.25
    f0 = 60e9
    lam_d = 299792458.0 / (f0 * np.sqrt(eps))
    slab = [Layer(eps_r=eps, tan_d=0.0, thickness_m=lam_d / 2.0)]
    s11, _ = stack_sparams(slab, np.array([f0]))
    assert abs(s11[0]) < 1e-10


def test_lossy_slab_absorbs():
    """With tan_d > 0, transmitted+reflected power drops below unity."""
    slab = [Layer(eps_r=4.0, tan_d=0.05, thickness_m=2.0e-3)]
    s11, s21 = stack_sparams(slab, np.array([60e9]))
    assert (np.abs(s11[0]) ** 2 + np.abs(s21[0]) ** 2) < 0.99


def test_reciprocity_of_asymmetric_stack():
    """S21 == S12 for any reciprocal stack (checked via reversed layer order)."""
    stack = [
        Layer(eps_r=2.55, tan_d=0.01, thickness_m=0.4e-3),
        Layer(eps_r=9.8, tan_d=0.0001, thickness_m=0.3e-3),
        Layer(eps_r=3.5, tan_d=0.02, thickness_m=2.0e-3),
    ]
    _, s21_fwd = stack_sparams(stack, F_55_70)
    _, s21_rev = stack_sparams(list(reversed(stack)), F_55_70)
    assert np.allclose(s21_fwd, s21_rev, atol=1e-10)


def test_capsule_stack_contains_fill_layer_and_responds_to_fill():
    """The capsule stack builder produces spectra that depend on fill_epsr."""
    design = {
        "front_layers": [(9.8, 0.0001, 0.3e-3)],
        "back_layers": [(9.8, 0.0001, 0.3e-3)],
    }
    s11_a, s21_a = capsule_stack(design, fill_epsr=3.0, fill_tand=0.02, freq_hz=F_55_70)
    s11_b, s21_b = capsule_stack(design, fill_epsr=3.5, fill_tand=0.02, freq_hz=F_55_70)
    assert s11_a.shape == F_55_70.shape
    assert not np.allclose(s21_a, s21_b, atol=1e-6)


def test_capsule_stack_fixed_geometry_matches_readme():
    """Shell 0.10 mm and fill 2.00 mm from the capsule README are baked in:
    with no extra design layers, the stack is shell/fill/shell plus PLA skin."""
    design = {"front_layers": [], "back_layers": []}
    s11_air, _ = capsule_stack(design, fill_epsr=1.0, fill_tand=0.0, freq_hz=np.array([60e9]))
    s11_water, _ = capsule_stack(design, fill_epsr=20.0, fill_tand=0.3, freq_hz=np.array([60e9]))
    # A high-permittivity lossy fill must change the reflection strongly.
    assert abs(abs(s11_air[0]) - abs(s11_water[0])) > 0.05
