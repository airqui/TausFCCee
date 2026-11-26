"""Synthetic tests for the daughters-only rho polarimeter and selector."""
import math

import pytest

from modules.fcc_tau_spin import (
    FourMomentum,
    MCParticleRecord,
    boost_four_vector,
    find_tau_branches,
    inspect_terminal_rho_decay,
    polarimetric_rho_nu,
)


P4 = FourMomentum(0.0, 0.0, 1.0, 1.0)


def particle(index, pdg, *, parents=(), children=()):
    return MCParticleRecord(index, pdg, 2, P4, tuple(parents), tuple(children))


def components(vector):
    return (vector.px, vector.py, vector.pz, vector.energy)


def dot(left, right):
    return (
        left.energy * right.energy
        - left.px * right.px
        - left.py * right.py
        - left.pz * right.pz
    )


@pytest.mark.parametrize(
    ("tau_pdg", "charged_pion_pdg", "neutrino_pdg"),
    ((15, -211, 16), (-15, 211, -16)),
)
def test_flattened_rho_decay_is_clean(tau_pdg, charged_pion_pdg, neutrino_pdg):
    particles = (
        particle(0, tau_pdg, children=(1, 2, 3)),
        particle(1, charged_pion_pdg, parents=(0,)),
        particle(2, 111, parents=(0,)),
        particle(3, neutrino_pdg, parents=(0,)),
    )
    branch = find_tau_branches(particles, tau_pdg)[0]
    decay = inspect_terminal_rho_decay(particles, branch)
    assert decay.classification == "rho_nu_clean"
    assert decay.final_indices == (1, 2, 3)
    assert decay.charged_pion_index == 1
    assert decay.neutral_pion_index == 2
    assert decay.neutrino_index == 3


def test_explicit_rho_is_resolved_but_stored_pi0_is_not_expanded():
    particles = (
        particle(0, 15, children=(1, 2)),
        particle(1, -213, parents=(0,), children=(3, 4)),
        particle(2, 16, parents=(0,)),
        particle(3, -211, parents=(1,)),
        particle(4, 111, parents=(1,), children=(5, 6)),
        particle(5, 22, parents=(4,)),
        particle(6, 22, parents=(4,)),
    )
    decay = inspect_terminal_rho_decay(
        particles, find_tau_branches(particles, 15)[0],
    )
    assert decay.classification == "rho_nu_clean"
    assert decay.final_indices == (3, 4, 2)
    assert decay.final_pdgs == (-211, 111, 16)


def test_direct_radiative_rho_decay_is_classified_separately():
    particles = (
        particle(0, -15, children=(1, 2, 3, 4)),
        particle(1, 211, parents=(0,)),
        particle(2, 111, parents=(0,)),
        particle(3, -16, parents=(0,)),
        particle(4, 22, parents=(0,)),
    )
    decay = inspect_terminal_rho_decay(
        particles, find_tau_branches(particles, -15)[0],
    )
    assert decay.classification == "rho_nu_with_direct_photon"
    assert decay.direct_photon_indices == (4,)


def symmetric_decay():
    pion_mass = 0.14
    transverse = 0.30
    longitudinal = 0.20
    pion_energy = math.sqrt(
        pion_mass**2 + transverse**2 + longitudinal**2,
    )
    charged = FourMomentum(transverse, 0.0, longitudinal, pion_energy)
    neutral = FourMomentum(-transverse, 0.0, longitudinal, pion_energy)
    neutrino = FourMomentum(0.0, 0.0, -2.0 * longitudinal, 2.0 * longitudinal)
    tau = FourMomentum(0.0, 0.0, 0.0, 2.0 * pion_energy + neutrino.energy)
    return tau, charged, neutral, neutrino


@pytest.mark.parametrize(
    ("tau_pdg", "expected_z"), ((15, -1.0), (-15, 1.0)),
)
def test_rho_polarimeter_symmetric_charge_convention(tau_pdg, expected_z):
    result = polarimetric_rho_nu(*symmetric_decay(), tau_pdg)
    assert components(result) == pytest.approx((0.0, 0.0, expected_z, 1.0))


def generic_decay():
    charged = FourMomentum(
        0.30, 0.10, 0.20, math.sqrt(0.14**2 + 0.30**2 + 0.10**2 + 0.20**2),
    )
    neutral = FourMomentum(
        -0.30, -0.10, 0.30,
        math.sqrt(0.135**2 + 0.30**2 + 0.10**2 + 0.30**2),
    )
    neutrino = FourMomentum(0.0, 0.0, -0.50, 0.50)
    tau = FourMomentum(0.0, 0.0, 0.0, charged.energy + neutral.energy + 0.50)
    return tau, charged, neutral, neutrino


def test_rho_polarimeter_generic_source_formula_values_for_both_charges():
    decay = generic_decay()
    minus = polarimetric_rho_nu(*decay, 15)
    plus = polarimetric_rho_nu(*decay, -15)
    expected = (
        -0.4528166749422986,
        -0.1509388916474329,
        -0.8787346071951676,
        1.0,
    )
    assert components(minus) == pytest.approx(expected, rel=1.0e-13, abs=1.0e-13)
    assert components(plus) == pytest.approx(
        (-expected[0], -expected[1], -expected[2], 1.0),
        rel=1.0e-13,
        abs=1.0e-13,
    )


@pytest.mark.parametrize("tau_pdg", (15, -15))
def test_rho_polarimeter_common_boost_and_inverse_consistency(tau_pdg):
    rest = generic_decay()
    frame = FourMomentum(0.4, -0.3, 1.2, 2.3)
    lab = tuple(boost_four_vector(vector, frame, to_rest=False) for vector in rest)
    result_rest = polarimetric_rho_nu(*rest, tau_pdg)
    result_lab = polarimetric_rho_nu(*lab, tau_pdg)
    expected_lab = boost_four_vector(result_rest, frame, to_rest=False)
    recovered = boost_four_vector(result_lab, frame, to_rest=True)
    assert components(result_lab) == pytest.approx(
        components(expected_lab), rel=2.0e-13, abs=2.0e-13,
    )
    assert components(recovered) == pytest.approx(
        components(result_rest), rel=2.0e-13, abs=2.0e-13,
    )


@pytest.mark.parametrize("tau_pdg", (15, -15))
def test_rho_polarimeter_required_covariant_invariants(tau_pdg):
    tau, charged, neutral, neutrino = generic_decay()
    result = polarimetric_rho_nu(tau, charged, neutral, neutrino, tau_pdg)
    tau_mass = math.sqrt(dot(tau, tau))
    assert dot(tau, result) == pytest.approx(tau_mass, abs=2.0e-13)
    assert dot(result, result) == pytest.approx(0.0, abs=3.0e-13)
