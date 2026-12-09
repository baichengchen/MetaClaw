"""Tests for the Fisher-information screening module.

fim_screen turns a complex-valued forward model S(theta) plus an instrument
noise model into a Fisher information matrix, Cramer-Rao bounds, and an
identifiability verdict — the estimation-task acceptance test for
agent-proposed sensing hardware.
"""

from __future__ import annotations

import numpy as np
import pytest

from fim_screen import (
    complex_jacobian,
    fisher_information,
    crb_stddev,
    identifiability_screen,
)


def test_jacobian_of_linear_model_is_exact():
    """d/dtheta of c*theta is c, recovered by finite differences."""
    c = np.array([1.0 + 2.0j, -0.5j, 3.0])

    def forward(theta):
        return c * theta[0]

    jac = complex_jacobian(forward, np.array([1.7]), delta=1e-4)
    assert jac.shape == (3, 1)
    assert np.allclose(jac[:, 0], c, atol=1e-6)


def test_fim_matches_closed_form_for_linear_gaussian_model():
    """For y = c*theta + n with circular complex noise E|n_i|^2 = sigma^2,
    the Fisher information is (2/sigma^2) * sum_i |c_i|^2."""
    c = np.array([1.0 + 1.0j, 2.0, 0.5j])
    sigma2 = 1e-4
    jac = c.reshape(-1, 1)
    fim = fisher_information(jac, noise_var=sigma2)
    expected = 2.0 / sigma2 * np.sum(np.abs(c) ** 2)
    assert fim.shape == (1, 1)
    assert np.isclose(fim[0, 0], expected, rtol=1e-12)


def test_crb_predicts_ml_estimator_variance_monte_carlo():
    """Monte-Carlo ML estimation on the linear model hits the CRB (efficient
    estimator exists for linear Gaussian), within statistical tolerance."""
    rng = np.random.default_rng(20260810)
    c = np.array([1.0 + 0.5j, -1.0j, 2.0, 0.3 + 0.3j])
    sigma2 = 1e-3
    theta_true = 2.5
    n_trials = 4000

    fim = fisher_information(c.reshape(-1, 1), noise_var=sigma2)
    crb_std = crb_stddev(fim)[0]

    # ML estimate for linear model: theta_hat = Re(c^H y) / |c|^2
    norm2 = np.sum(np.abs(c) ** 2)
    noise = np.sqrt(sigma2 / 2.0) * (
        rng.standard_normal((n_trials, c.size)) + 1j * rng.standard_normal((n_trials, c.size))
    )
    y = c * theta_true + noise
    theta_hat = np.real(y @ np.conj(c)) / norm2

    empirical_std = np.std(theta_hat)
    assert np.isclose(empirical_std, crb_std, rtol=0.05)


def test_rank_deficient_fim_is_flagged():
    """A parameter that does not affect the output makes the FIM singular;
    the screen must report not-identifiable rather than a finite CRB."""
    c = np.array([1.0, 1.0j, 2.0])

    def forward(theta):
        return c * theta[0]  # theta[1] has no effect

    jac = complex_jacobian(forward, np.array([1.0, 5.0]), delta=1e-4)
    fim = fisher_information(jac, noise_var=1e-4)
    verdict = identifiability_screen(fim)
    assert verdict.identifiable is False
    assert verdict.rank == 1


def test_well_conditioned_fim_passes_screen():
    def forward(theta):
        return np.array([theta[0] + 1j * theta[1], theta[0] - theta[1], 2.0 * theta[1] + 0j])

    jac = complex_jacobian(forward, np.array([1.0, 1.0]), delta=1e-5)
    fim = fisher_information(jac, noise_var=1e-4)
    verdict = identifiability_screen(fim)
    assert verdict.identifiable is True
    assert verdict.rank == 2
    assert verdict.condition_number < 1e3
