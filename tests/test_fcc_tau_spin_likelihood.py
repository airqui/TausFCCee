"""Deterministic tests for the common longitudinal-polarization likelihood."""
import math

import pytest

from modules.fcc_tau_spin import (
    fit_longitudinal_polarization,
    longitudinal_polarization_log_likelihood,
    longitudinal_polarization_score,
)


def test_symmetric_sample_has_zero_maximum():
    fit = fit_longitudinal_polarization((-0.8, -0.4, 0.4, 0.8))
    assert fit.p_hat == pytest.approx(0.0, abs=1.0e-13)
    assert fit.interval_low < 0.0 < fit.interval_high


@pytest.mark.parametrize(
    ("values", "expected"),
    (
        ((0.5, 0.5, -0.5), 2.0 / 3.0),
        ((-0.5, -0.5, 0.5), -2.0 / 3.0),
    ),
)
def test_known_interior_score_roots(values, expected):
    fit = fit_longitudinal_polarization(values)
    assert fit.p_hat == pytest.approx(expected, abs=1.0e-13)
    assert longitudinal_polarization_score(values, fit.p_hat) == pytest.approx(
        0.0, abs=1.0e-13,
    )


@pytest.mark.parametrize(
    ("values", "expected", "truncated"),
    (
        ((0.2, 0.4, 0.9), 1.0, "upper"),
        ((-0.2, -0.4, -0.9), -1.0, "lower"),
    ),
)
def test_physical_boundary_maxima(values, expected, truncated):
    fit = fit_longitudinal_polarization(values)
    assert fit.p_hat == expected
    assert getattr(fit, f"{truncated}_truncated")


def test_endpoint_singularities_are_handled():
    fit = fit_longitudinal_polarization((-1.0, 0.25, 0.75))
    assert math.isfinite(fit.p_hat)
    assert math.isfinite(fit.log_likelihood_max)
    assert longitudinal_polarization_log_likelihood((-1.0,), 1.0) == -math.inf


def test_mixed_pi_rho_like_values_have_interior_maximum():
    values = (-0.91, -0.44, -0.12, 0.08, 0.31, 0.77)
    fit = fit_longitudinal_polarization(values)
    assert -1.0 < fit.p_hat < 1.0
    assert abs(longitudinal_polarization_score(values, fit.p_hat)) < 1.0e-12


def test_permutation_invariance():
    values = (-0.81, -0.13, 0.22, 0.56, 0.73)
    forward = fit_longitudinal_polarization(values)
    reverse = fit_longitudinal_polarization(tuple(reversed(values)))
    assert forward.p_hat == pytest.approx(reverse.p_hat, abs=1.0e-14)
    assert forward.interval_low == pytest.approx(reverse.interval_low, abs=1.0e-14)
    assert forward.interval_high == pytest.approx(reverse.interval_high, abs=1.0e-14)


def test_score_root_is_likelihood_maximum():
    values = (-0.85, -0.3, 0.15, 0.4, 0.62)
    fit = fit_longitudinal_polarization(values)
    epsilon = 1.0e-5
    center = longitudinal_polarization_log_likelihood(values, fit.p_hat)
    assert center > longitudinal_polarization_log_likelihood(
        values, fit.p_hat - epsilon,
    )
    assert center > longitudinal_polarization_log_likelihood(
        values, fit.p_hat + epsilon,
    )
