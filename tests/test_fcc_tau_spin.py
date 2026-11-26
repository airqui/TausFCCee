import math
from types import SimpleNamespace

import pytest

from modules.fcc_tau_spin import (
    FourMomentum,
    MCParticleRecord,
    RunningMoments,
    boost_by_beta,
    boost_four_vector,
    cos_theta_tau_minus,
    find_tau_branches,
    generator_lab_to_sim,
    inspect_terminal_decay,
    pi_nu_polarimeter_validation,
    polarimetric_pi_nu,
    read_kkmc_hepmc_tau_metadata,
    read_kkmc_tau_metadata,
    records_from_hepmc_event,
    records_from_stdhep_event,
    sim_to_generator_lab,
    tau_minus_pi_nu_observables,
)


P4 = FourMomentum(0.0, 0.0, 1.0, 1.0)


def particle(index, pdg, *, parents=(), children=()):
    return MCParticleRecord(index, pdg, 2, P4, tuple(parents), tuple(children))


def test_direct_tau_to_pi_nu_is_terminal_and_clean():
    particles = (
        particle(0, 15, children=(1, 2)),
        particle(1, -211, parents=(0,)),
        particle(2, 16, parents=(0,)),
    )
    branch = find_tau_branches(particles, 15)[0]
    assert branch.copies == (0,)
    assert inspect_terminal_decay(particles, branch).classification == "pi_nu_clean"


def test_one_self_copy_selects_last_same_sign_tau():
    particles = (
        particle(0, 15, children=(1, 2)),
        particle(1, 15, parents=(0,), children=(3, 4)),
        particle(2, 22, parents=(0,)),
        particle(3, -211, parents=(1,)),
        particle(4, 16, parents=(1,)),
    )
    branch = find_tau_branches(particles, 15)[0]
    assert branch.copies == (0, 1)
    assert branch.terminal_index == 1
    assert inspect_terminal_decay(particles, branch).classification == "pi_nu_clean"


def test_two_self_copies_select_deterministic_last_tau():
    particles = (
        particle(0, 15, children=(1, 2)),
        particle(1, 15, parents=(0,), children=(3, 4)),
        particle(2, 22, parents=(0,)),
        particle(3, 15, parents=(1,), children=(5, 6)),
        particle(4, 22, parents=(1,)),
        particle(5, -211, parents=(3,)),
        particle(6, 16, parents=(3,)),
    )
    branch = find_tau_branches(particles, 15)[0]
    assert branch.copies == (0, 1, 3)
    assert branch.terminal_index == 3


def test_opposite_sign_tau_daughter_does_not_extend_same_sign_branch():
    particles = (
        particle(0, 15, children=(1,)),
        particle(1, -15, parents=(0,), children=(2, 3)),
        particle(2, 211, parents=(1,)),
        particle(3, -16, parents=(1,)),
    )
    minus = find_tau_branches(particles, 15)[0]
    plus = find_tau_branches(particles, -15)[0]
    assert minus.copies == (0,)
    assert plus.copies == (1,)


def test_terminal_radiative_pi_nu_is_reported_as_other_with_photon():
    particles = (
        particle(0, -15, children=(1, 2, 3)),
        particle(1, 211, parents=(0,)),
        particle(2, -16, parents=(0,)),
        particle(3, 22, parents=(0,)),
    )
    decay = inspect_terminal_decay(particles, find_tau_branches(particles, -15)[0])
    assert decay.classification == "other"
    assert decay.photon_indices == (3,)


def test_kkmc_metadata_uses_validated_hepmc_id_offset():
    class Frame:
        values = {
            "approximateHelicity_6": "-1",
            "polarimetricInLabFrame_6": "1.0 2.0 3.0 4.0",
        }

        def get_parameter(self, name):
            return self.values[name]

    metadata = read_kkmc_tau_metadata(Frame(), particle(5, 15))
    assert metadata.hepmc_particle_id == 6
    assert metadata.approximate_helicity == -1.0
    assert metadata.polarimetric_in_lab_frame == (1.0, 2.0, 3.0, 4.0)


def p4_tuple(vector):
    return (vector.px, vector.py, vector.pz, vector.energy)


def minkowski_square(vector):
    return (
        vector.energy * vector.energy
        - vector.px * vector.px
        - vector.py * vector.py
        - vector.pz * vector.pz
    )


@pytest.mark.parametrize(
    ("tau_pdg", "pion_px", "expected_x"),
    (
        (15, 1.0, 1.0),
        (15, -1.0, -1.0),
        (-15, 1.0, -1.0),
        (-15, -1.0, 1.0),
    ),
)
def test_pi_polarimeter_axis_aligned_charge_conventions(tau_pdg, pion_px, expected_x):
    tau = FourMomentum(0.0, 0.0, 0.0, 2.0)
    pion = FourMomentum(pion_px, 0.0, 0.0, math.sqrt(1.0 + 0.14**2))
    result = polarimetric_pi_nu(tau, pion, tau_pdg)
    assert p4_tuple(result) == pytest.approx((expected_x, 0.0, 0.0, 1.0))


def test_pi_polarimeter_generic_rest_direction_for_both_charges():
    tau = FourMomentum(0.0, 0.0, 0.0, 4.0)
    pion = FourMomentum(1.0, 2.0, 2.0, math.sqrt(9.0 + 0.14**2))
    minus = polarimetric_pi_nu(tau, pion, 15)
    plus = polarimetric_pi_nu(tau, pion, -15)
    assert p4_tuple(minus) == pytest.approx((1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0))
    assert p4_tuple(plus) == pytest.approx((-1.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0, 1.0))


def test_pi_polarimeter_boost_and_inverse_rest_consistency():
    tau_lab = FourMomentum(0.0, 0.0, 1.5, 2.5)
    pion_rest = FourMomentum(0.3, 0.4, 0.5, math.sqrt(0.5 + 0.14**2))
    pion_lab = boost_four_vector(pion_rest, tau_lab, to_rest=False)
    expected_rest = FourMomentum(
        0.3 / math.sqrt(0.5),
        0.4 / math.sqrt(0.5),
        0.5 / math.sqrt(0.5),
        1.0,
    )
    expected_lab = boost_four_vector(expected_rest, tau_lab, to_rest=False)

    result = polarimetric_pi_nu(tau_lab, pion_lab, 15)
    recovered_rest = boost_four_vector(result, tau_lab, to_rest=True)

    assert p4_tuple(result) == pytest.approx(p4_tuple(expected_lab), rel=1e-13, abs=1e-13)
    assert p4_tuple(recovered_rest) == pytest.approx(p4_tuple(expected_rest), rel=1e-13, abs=1e-13)
    assert minkowski_square(result) == pytest.approx(0.0, abs=1e-13)
    assert minkowski_square(pion_lab) == pytest.approx(minkowski_square(pion_rest), abs=1e-13)


def test_generator_to_sim_is_positive_x_boost_and_inverse_round_trip():
    beta_x = 0.2
    vector = FourMomentum(1.0, 2.0, 3.0, 5.0)
    gamma = 1.0 / math.sqrt(1.0 - beta_x**2)
    transformed = generator_lab_to_sim(vector, beta_x)
    assert p4_tuple(transformed) == pytest.approx((
        gamma * (1.0 + beta_x * 5.0),
        2.0,
        3.0,
        gamma * (5.0 + beta_x * 1.0),
    ))
    recovered = sim_to_generator_lab(transformed, beta_x)
    assert p4_tuple(recovered) == pytest.approx(p4_tuple(vector), rel=1e-14, abs=1e-14)


def test_generator_to_sim_preserves_mass_and_null_vector():
    beta_x = math.sin(0.015)
    massive = FourMomentum(1.0, -2.0, 0.5, 4.0)
    null = FourMomentum(0.6, 0.0, 0.8, 1.0)
    assert minkowski_square(generator_lab_to_sim(massive, beta_x)) == pytest.approx(
        minkowski_square(massive), abs=1e-14,
    )
    assert minkowski_square(generator_lab_to_sim(null, beta_x)) == pytest.approx(
        0.0, abs=1e-14,
    )


def test_generator_to_sim_transforms_symmetric_beam_pair():
    beta_x = math.sin(0.015)
    energy = 45.594
    pz = math.sqrt(energy * energy - 0.000511**2)
    electron = FourMomentum(0.0, 0.0, pz, energy)
    positron = FourMomentum(0.0, 0.0, -pz, energy)
    minus_sim = generator_lab_to_sim(electron, beta_x)
    plus_sim = generator_lab_to_sim(positron, beta_x)
    gamma = 1.0 / math.sqrt(1.0 - beta_x**2)

    assert minus_sim.px == pytest.approx(gamma * beta_x * energy)
    assert plus_sim.px == pytest.approx(gamma * beta_x * energy)
    assert minus_sim.pz == pytest.approx(pz)
    assert plus_sim.pz == pytest.approx(-pz)
    assert minus_sim.px + plus_sim.px == pytest.approx(2.0 * gamma * beta_x * energy)
    assert minus_sim.energy + plus_sim.energy == pytest.approx(2.0 * gamma * energy)


def test_hepmc_adapter_preserves_graph_and_reads_tau_attributes():
    def raw_particle(identifier, pdg, status, momentum):
        particle = SimpleNamespace(
            id=identifier,
            pid=pdg,
            status=status,
            momentum=SimpleNamespace(
                px=momentum[0], py=momentum[1], pz=momentum[2], e=momentum[3],
            ),
            production_vertex=None,
            end_vertex=None,
            attributes={},
        )
        return particle

    electron = raw_particle(1, 11, 4, (0.0, 0.0, 45.6, 45.6))
    positron = raw_particle(2, -11, 4, (0.0, 0.0, -45.6, 45.6))
    tau = raw_particle(6, 15, 2, (0.0, 0.0, 3.0, 3.5))
    pion = raw_particle(8, -211, 1, (0.2, 0.1, 1.0, 1.1))
    neutrino = raw_particle(9, 16, 1, (-0.2, -0.1, 2.0, 2.0))
    production = SimpleNamespace(
        particles_in=(electron, positron), particles_out=(tau,),
    )
    decay = SimpleNamespace(particles_in=(tau,), particles_out=(pion, neutrino))
    electron.end_vertex = production
    positron.end_vertex = production
    tau.production_vertex = production
    tau.end_vertex = decay
    pion.production_vertex = decay
    neutrino.production_vertex = decay
    tau.attributes = {
        "approximateHelicity": "-1",
        "polarimetricInLabFrame": "1.0 2.0 3.0 4.0",
    }

    records = records_from_hepmc_event(
        SimpleNamespace(particles=(electron, positron, tau, pion, neutrino)),
    )
    assert records[2].parents == (0, 1)
    assert records[2].children == (3, 4)
    branch = find_tau_branches(records, 15)[0]
    assert inspect_terminal_decay(records, branch).classification == "pi_nu_clean"
    metadata = read_kkmc_hepmc_tau_metadata(tau)
    assert metadata.hepmc_particle_id == 6
    assert metadata.approximate_helicity == -1.0
    assert metadata.polarimetric_in_lab_frame == (1.0, 2.0, 3.0, 4.0)


def test_stdhep_adapter_maps_collection_indices_and_graph():
    class RawParticle:
        def __init__(self, identifier, pdg, status, momentum):
            self.identifier = identifier
            self.pdg = pdg
            self.status = status
            self.momentum = momentum
            self.parents = []
            self.daughters = []

        def id(self):
            return self.identifier

        def getPDG(self):
            return self.pdg

        def getGeneratorStatus(self):
            return self.status

        def getMomentum(self):
            return self.momentum[:3]

        def getEnergy(self):
            return self.momentum[3]

        def getParents(self):
            return self.parents

        def getDaughters(self):
            return self.daughters

    electron = RawParticle(10, 11, 2, (0.0, 0.0, 45.6, 45.6))
    positron = RawParticle(20, -11, 2, (0.0, 0.0, -45.6, 45.6))
    tau = RawParticle(40, 15, 2, (0.0, 0.0, 3.0, 3.5))
    pion = RawParticle(70, -211, 1, (0.2, 0.1, 1.0, 1.1))
    neutrino = RawParticle(90, 16, 1, (-0.2, -0.1, 2.0, 2.0))
    electron.daughters = [tau]
    positron.daughters = [tau]
    tau.parents = [electron, positron]
    tau.daughters = [pion, neutrino]
    pion.parents = [tau]
    neutrino.parents = [tau]
    raw = (electron, positron, tau, pion, neutrino)

    class Collection:
        def getNumberOfElements(self):
            return len(raw)

        def getElementAt(self, index):
            return raw[index]

    event = SimpleNamespace(getCollection=lambda name: Collection())
    records = records_from_stdhep_event(event)

    assert records[2].parents == (0, 1)
    assert records[2].children == (3, 4)
    assert records[2].momentum == FourMomentum(0.0, 0.0, 3.0, 3.5)
    branch = find_tau_branches(records, 15)[0]
    assert branch.copies == (2,)
    assert inspect_terminal_decay(records, branch).classification == "pi_nu_clean"


def test_running_moments_matches_frozen_sample_statistics():
    values = (-0.9, -0.2, 0.1, 0.4, 0.8)
    moments = RunningMoments()
    for value in values:
        moments.add(value)

    assert moments.count == len(values)
    assert moments.mean == pytest.approx(sum(values) / len(values), abs=1e-15)
    expected_variance = sum((value - moments.mean) ** 2 for value in values) / (
        len(values) - 1
    )
    assert moments.sample_std == pytest.approx(math.sqrt(expected_variance), abs=1e-15)


def test_rest_frame_validation_diagnostics_are_analytic_and_not_renormalized():
    tau = FourMomentum(0.0, 0.0, 1.5, 2.5)
    pion_rest = FourMomentum(0.3, 0.4, 0.5, math.sqrt(0.5 + 0.14**2))
    pion_lab = boost_four_vector(pion_rest, tau, to_rest=False)
    expected_direction = (
        0.3 / math.sqrt(0.5),
        0.4 / math.sqrt(0.5),
        0.5 / math.sqrt(0.5),
    )
    stored_star = FourMomentum(
        1.00001 * expected_direction[0],
        1.00001 * expected_direction[1],
        1.00001 * expected_direction[2],
        1.00002,
    )
    stored_lab = boost_four_vector(stored_star, tau, to_rest=False)

    result = pi_nu_polarimeter_validation(tau, pion_lab, 15, stored_lab)

    assert result.direction_angle == pytest.approx(0.0, abs=1e-12)
    assert result.delta_ht == pytest.approx(2.0e-5, abs=1e-14)
    assert result.delta_norm == pytest.approx(1.0e-5, abs=1e-14)
    assert result.null_residual == pytest.approx(
        1.00002**2 - 1.00001**2, abs=1e-14,
    )
    assert result.tau_gamma == pytest.approx(1.25)


def synthetic_tau_pair(direction):
    tau_mass = 2.0
    tau_energy = 5.0
    momentum = math.sqrt(tau_energy**2 - tau_mass**2)
    norm = math.sqrt(sum(value * value for value in direction))
    unit = tuple(value / norm for value in direction)
    tau_minus = FourMomentum(
        momentum * unit[0], momentum * unit[1], momentum * unit[2], tau_energy,
    )
    tau_plus = FourMomentum(
        -momentum * unit[0], -momentum * unit[1], -momentum * unit[2], tau_energy,
    )
    electron = FourMomentum(0.0, 0.0, 10.0, 10.0)
    return electron, tau_minus, tau_plus, unit


@pytest.mark.parametrize(
    ("tau_direction", "expected"),
    (((0.0, 0.0, 1.0), 1.0), ((0.0, 0.0, -1.0), -1.0), ((1.0, 0.0, 0.0), 0.0)),
)
def test_tau_production_angle_axes(tau_direction, expected):
    electron, tau_minus, tau_plus, _ = synthetic_tau_pair(tau_direction)
    assert cos_theta_tau_minus(electron, tau_minus, tau_plus) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("pion_direction", "expected"),
    (((0.0, 0.0, 1.0), 1.0), ((0.0, 0.0, -1.0), -1.0), ((1.0, 0.0, 0.0), 0.0)),
)
def test_tau_minus_longitudinal_analyser_axes(pion_direction, expected):
    electron, tau_minus, tau_plus, _ = synthetic_tau_pair((0.0, 0.0, 1.0))
    pion_momentum = 0.8
    pion_rest = FourMomentum(
        pion_momentum * pion_direction[0],
        pion_momentum * pion_direction[1],
        pion_momentum * pion_direction[2],
        math.sqrt(pion_momentum**2 + 0.14**2),
    )
    pion_pair = boost_four_vector(pion_rest, tau_minus, to_rest=False)
    result = tau_minus_pi_nu_observables(electron, tau_minus, tau_plus, pion_pair)
    assert result.h_l == pytest.approx(expected, abs=1e-14)


def test_production_angle_and_longitudinal_analyser_are_common_boost_invariant():
    electron, tau_minus, tau_plus, axis = synthetic_tau_pair((1.0, 2.0, 3.0))
    pion_direction = (0.2, -0.7, 0.4)
    pion_norm = math.sqrt(sum(value * value for value in pion_direction))
    pion_direction = tuple(value / pion_norm for value in pion_direction)
    pion_rest = FourMomentum(
        0.9 * pion_direction[0], 0.9 * pion_direction[1], 0.9 * pion_direction[2],
        math.sqrt(0.9**2 + 0.14**2),
    )
    pion_pair = boost_four_vector(pion_rest, tau_minus, to_rest=False)
    reference = tau_minus_pi_nu_observables(
        electron, tau_minus, tau_plus, pion_pair,
    )
    assert reference.cos_theta_tau == pytest.approx(axis[2], abs=1e-14)
    assert reference.h_l == pytest.approx(
        sum(a * b for a, b in zip(axis, pion_direction)), abs=1e-14,
    )

    for beta in ((0.12, -0.07, 0.23), (0.0, 0.0, 0.35)):
        boosted = tau_minus_pi_nu_observables(
            boost_by_beta(electron, beta),
            boost_by_beta(tau_minus, beta),
            boost_by_beta(tau_plus, beta),
            boost_by_beta(pion_pair, beta),
        )
        assert boosted.cos_theta_tau == pytest.approx(reference.cos_theta_tau, abs=2e-14)
        assert boosted.h_l == pytest.approx(reference.h_l, abs=2e-14)
        assert boosted.tau_pair_mass == pytest.approx(reference.tau_pair_mass, abs=2e-14)
