"""Minimal generator-level event layer for the FCC tau-spin benchmark.

The common observable must be derived from decay products.  KKMC metadata
handled here is validation-only and must never enter that observable.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FourMomentum:
    px: float
    py: float
    pz: float
    energy: float


@dataclass(frozen=True)
class MCParticleRecord:
    index: int
    pdg: int
    generator_status: int
    momentum: FourMomentum
    parents: tuple[int, ...]
    children: tuple[int, ...]


@dataclass(frozen=True)
class TauBranch:
    pdg: int
    copies: tuple[int, ...]

    @property
    def terminal_index(self) -> int:
        return self.copies[-1]


@dataclass(frozen=True)
class CanonicalDecay:
    classification: str
    terminal_tau_index: int
    daughter_indices: tuple[int, ...]
    daughter_pdgs: tuple[int, ...]
    pion_index: int | None
    neutrino_index: int | None
    photon_indices: tuple[int, ...]


@dataclass(frozen=True)
class CanonicalRhoDecay:
    """Canonical final products for the exclusive rho-like ``pi pi0 nu`` mode."""

    classification: str
    terminal_tau_index: int
    final_indices: tuple[int, ...]
    final_pdgs: tuple[int, ...]
    charged_pion_index: int | None
    neutral_pion_index: int | None
    neutrino_index: int | None
    direct_photon_indices: tuple[int, ...]


@dataclass(frozen=True)
class KKMCTauMetadata:
    hepmc_particle_id: int
    approximate_helicity: float
    polarimetric_in_lab_frame: tuple[float, float, float, float]


@dataclass(frozen=True)
class PiNuPolarimeterValidation:
    hstar_ours: FourMomentum
    hstar_kkmc: FourMomentum
    direction_angle: float
    delta_ht: float
    delta_norm: float
    null_residual: float
    tau_gamma: float


@dataclass(frozen=True)
class TauMinusPiNuObservables:
    cos_theta_tau: float
    h_l: float
    tau_pair_mass: float
    tau_minus_energy_pair_frame: float


@dataclass
class RunningMoments:
    """Numerically stable streaming moments for the frozen estimator."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def sample_std(self) -> float:
        if self.count < 2:
            return float("nan")
        return math.sqrt(self.m2 / (self.count - 1))


@dataclass(frozen=True)
class LongitudinalPolarizationFit:
    """Bounded maximum-likelihood result for ``prod_i (1 + P h_i)``."""

    p_hat: float
    log_likelihood_max: float
    interval_low: float
    interval_high: float
    lower_truncated: bool
    upper_truncated: bool
    n: int


def longitudinal_polarization_log_likelihood(
    h_values: tuple[float, ...] | list[float], polarization: float,
) -> float:
    """Return ``sum(log(1 + P h_i))`` on the physical ``P`` interval."""
    if not -1.0 <= polarization <= 1.0:
        raise ValueError("polarization must lie in [-1, 1]")
    result = 0.0
    for h_value in h_values:
        factor = 1.0 + polarization * h_value
        if factor <= 0.0:
            return float("-inf")
        result += math.log(factor)
    return result


def longitudinal_polarization_score(
    h_values: tuple[float, ...] | list[float], polarization: float,
) -> float:
    """Derivative of the longitudinal log likelihood with respect to ``P``."""
    result = 0.0
    for h_value in h_values:
        denominator = 1.0 + polarization * h_value
        if denominator == 0.0:
            return math.copysign(float("inf"), h_value)
        result += h_value / denominator
    return result


def _bisect_root(function, low: float, high: float, *, increasing: bool) -> float:
    """Bisect a monotonic function whose root is bracketed by the endpoints."""
    for _ in range(200):
        middle = 0.5 * (low + high)
        value = function(middle)
        if abs(high - low) <= 2.0e-14:
            return middle
        if (value < 0.0) == increasing:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def fit_longitudinal_polarization(
    h_values: tuple[float, ...] | list[float],
) -> LongitudinalPolarizationFit:
    """Fit ``P`` in ``[-1,1]`` and form its ``-2 Delta log L = 1`` interval.

    Endpoint likelihoods are evaluated exactly. The score is evaluated one
    floating-point step inside each endpoint so that samples containing
    ``h=+/-1`` are handled without endpoint singularities.
    """
    values = tuple(float(value) for value in h_values)
    if not values:
        raise ValueError("at least one polarimeter value is required")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("polarimeter values must be finite")
    if any(not -1.0 <= value <= 1.0 for value in values):
        raise ValueError("polarimeter values must lie in [-1, 1]")

    left_inside = math.nextafter(-1.0, 0.0)
    right_inside = math.nextafter(1.0, 0.0)
    score_left = longitudinal_polarization_score(values, left_inside)
    score_right = longitudinal_polarization_score(values, right_inside)
    if score_left <= 0.0:
        p_hat = -1.0
    elif score_right >= 0.0:
        p_hat = 1.0
    else:
        p_hat = _bisect_root(
            lambda value: longitudinal_polarization_score(values, value),
            -1.0,
            1.0,
            increasing=False,
        )

    maximum = longitudinal_polarization_log_likelihood(values, p_hat)
    target = maximum - 0.5
    lower_value = longitudinal_polarization_log_likelihood(values, -1.0)
    upper_value = longitudinal_polarization_log_likelihood(values, 1.0)

    lower_truncated = lower_value >= target
    if lower_truncated:
        interval_low = -1.0
    else:
        interval_low = _bisect_root(
            lambda value: longitudinal_polarization_log_likelihood(values, value) - target,
            -1.0,
            p_hat,
            increasing=True,
        )

    upper_truncated = upper_value >= target
    if upper_truncated:
        interval_high = 1.0
    else:
        interval_high = _bisect_root(
            lambda value: longitudinal_polarization_log_likelihood(values, value) - target,
            p_hat,
            1.0,
            increasing=False,
        )

    return LongitudinalPolarizationFit(
        p_hat=p_hat,
        log_likelihood_max=maximum,
        interval_low=interval_low,
        interval_high=interval_high,
        lower_truncated=lower_truncated,
        upper_truncated=upper_truncated,
        n=len(values),
    )


def boost_by_beta(
    vector: FourMomentum, beta: tuple[float, float, float],
) -> FourMomentum:
    """Apply an active Lorentz boost with velocity ``beta``.

    The convention is ``E' = gamma * (E + beta dot p)``. Negating all three
    beta components gives the exact inverse transformation.
    """
    beta2 = sum(value * value for value in beta)
    if beta2 >= 1.0:
        raise ValueError("boost velocity must satisfy |beta| < 1")
    if beta2 == 0.0:
        return vector
    gamma = 1.0 / math.sqrt(1.0 - beta2)
    spatial = (vector.px, vector.py, vector.pz)
    beta_dot_p = sum(b * p for b, p in zip(beta, spatial))
    energy = gamma * (vector.energy + beta_dot_p)
    coefficient = (gamma - 1.0) * beta_dot_p / beta2 + gamma * vector.energy
    transformed = tuple(p + coefficient * b for p, b in zip(spatial, beta))
    return FourMomentum(*transformed, energy)


def generator_lab_to_sim(vector: FourMomentum, beta_x: float) -> FourMomentum:
    """Transform generator-lab components to SIM using the beam-derived +x boost."""
    return boost_by_beta(vector, (float(beta_x), 0.0, 0.0))


def sim_to_generator_lab(vector: FourMomentum, beta_x: float) -> FourMomentum:
    """Apply the inverse of :func:`generator_lab_to_sim`."""
    return boost_by_beta(vector, (-float(beta_x), 0.0, 0.0))


def boost_four_vector(
    vector: FourMomentum, frame: FourMomentum, *, to_rest: bool,
) -> FourMomentum:
    """Apply the rotation-free boost defined by a timelike ``frame``.

    ``to_rest=True`` maps the input from the frame's lab coordinates to its
    rest frame; ``False`` performs the inverse transformation.  Components
    follow the project convention ``(px, py, pz, energy)`` and metric
    ``energy**2 - |p|**2``.
    """
    if frame.energy <= 0.0:
        raise ValueError("boost frame must have positive energy")
    beta = (frame.px / frame.energy, frame.py / frame.energy, frame.pz / frame.energy)
    beta2 = sum(value * value for value in beta)
    if beta2 >= 1.0:
        raise ValueError("boost frame must be timelike")
    if beta2 == 0.0:
        return vector
    gamma = 1.0 / math.sqrt(1.0 - beta2)
    spatial = (vector.px, vector.py, vector.pz)
    beta_dot_p = sum(b * p for b, p in zip(beta, spatial))
    direction = -1.0 if to_rest else 1.0
    energy = gamma * (vector.energy + direction * beta_dot_p)
    coefficient = (gamma - 1.0) * beta_dot_p / beta2 + direction * gamma * vector.energy
    transformed = tuple(p + coefficient * b for p, b in zip(spatial, beta))
    return FourMomentum(*transformed, energy)


def polarimetric_pi_nu(
    tau: FourMomentum, pion: FourMomentum, tau_pdg: int,
) -> FourMomentum:
    """Reconstruct the KKMC/TAUOLA clean ``pi nu`` polarimetric four-vector.

    This is a daughters-only calculation: no generator spin metadata enters.
    The convention is fixed by KKMCee 5.01 ``TauPair::ImprintSpin`` and its
    bundled TAUOLA ``DADNEW``/``DAM1PI`` implementation.  In the tau rest
    frame the object is ``(+pion_hat, 1)`` for PDG +15 (tau-) and
    ``(-pion_hat, 1)`` for PDG -15 (tau+).  It is then Lorentz-boosted to the
    lab as ``(x, y, z, t)``.
    """
    if int(tau_pdg) not in (15, -15):
        raise ValueError("tau PDG must be +15 or -15")
    pion_rest = boost_four_vector(pion, tau, to_rest=True)
    magnitude = math.sqrt(
        pion_rest.px * pion_rest.px
        + pion_rest.py * pion_rest.py
        + pion_rest.pz * pion_rest.pz
    )
    if magnitude == 0.0:
        raise ValueError("pion has zero momentum in the tau rest frame")
    charge_sign = 1.0 if int(tau_pdg) == 15 else -1.0
    polarimetric_rest = FourMomentum(
        charge_sign * pion_rest.px / magnitude,
        charge_sign * pion_rest.py / magnitude,
        charge_sign * pion_rest.pz / magnitude,
        1.0,
    )
    return boost_four_vector(polarimetric_rest, tau, to_rest=False)


def _minkowski_dot(left: FourMomentum, right: FourMomentum) -> float:
    return (
        left.energy * right.energy
        - left.px * right.px
        - left.py * right.py
        - left.pz * right.pz
    )


def _scale_four(vector: FourMomentum, factor: float) -> FourMomentum:
    return FourMomentum(
        factor * vector.px,
        factor * vector.py,
        factor * vector.pz,
        factor * vector.energy,
    )


def _add_four(left: FourMomentum, right: FourMomentum) -> FourMomentum:
    return FourMomentum(
        left.px + right.px,
        left.py + right.py,
        left.pz + right.pz,
        left.energy + right.energy,
    )


def _subtract_four(left: FourMomentum, right: FourMomentum) -> FourMomentum:
    return _add_four(left, _scale_four(right, -1.0))


def polarimetric_rho_nu(
    tau: FourMomentum,
    charged_pion: FourMomentum,
    neutral_pion: FourMomentum,
    neutrino: FourMomentum,
    tau_pdg: int,
) -> FourMomentum:
    """Return the daughters-only TAUOLA ``pi pi0 nu`` polarimetric vector.

    This implements the real-current branch used by KKMCee/TAUOLA routines
    ``CURR_PIPI0``, ``CLVEC``, ``DAM2PI`` and ``DADNEW``.  With metric
    ``(+---)``, let ``P = p_ch + p_0`` and form the transverse current
    ``q = p_ch - p_0 - P ((p_ch-p_0).P)/P^2``.  Then

    ``A = 2 (p_nu.q) q - q^2 p_nu`` and
    ``A_perp = A - p_tau (p_tau.A)/m_tau^2``.

    The lab-frame vector is
    ``h = p_tau/m_tau + s m_tau A_perp/(p_tau.A)``, where ``s=+1`` for
    tau- (PDG +15) and ``s=-1`` for tau+ (PDG -15).  In the tau rest
    frame this is ``(s A_vec/A_0, 1)``.  The common complex pion form factor
    cancels from the normalized polarimeter.  No spin metadata enters.
    """
    if int(tau_pdg) not in (15, -15):
        raise ValueError("tau PDG must be +15 or -15")
    tau_mass2 = _minkowski_dot(tau, tau)
    if tau_mass2 <= 0.0:
        raise ValueError("tau four-momentum must be timelike")
    dipion = _add_four(charged_pion, neutral_pion)
    dipion_mass2 = _minkowski_dot(dipion, dipion)
    if dipion_mass2 <= 0.0:
        raise ValueError("dipion four-momentum must be timelike")
    difference = _subtract_four(charged_pion, neutral_pion)
    current = _subtract_four(
        difference,
        _scale_four(
            dipion,
            _minkowski_dot(difference, dipion) / dipion_mass2,
        ),
    )
    current2 = _minkowski_dot(current, current)
    nu_dot_current = _minkowski_dot(neutrino, current)
    analyser = _subtract_four(
        _scale_four(current, 2.0 * nu_dot_current),
        _scale_four(neutrino, current2),
    )
    tau_dot_analyser = _minkowski_dot(tau, analyser)
    if tau_dot_analyser == 0.0:
        raise ValueError("rho polarimeter normalization is zero")
    analyser_perp = _subtract_four(
        analyser,
        _scale_four(tau, tau_dot_analyser / tau_mass2),
    )
    tau_mass = math.sqrt(tau_mass2)
    charge_sign = 1.0 if int(tau_pdg) == 15 else -1.0
    return _add_four(
        _scale_four(tau, 1.0 / tau_mass),
        _scale_four(
            analyser_perp,
            charge_sign * tau_mass / tau_dot_analyser,
        ),
    )


def pi_nu_polarimeter_validation(
    tau: FourMomentum,
    pion: FourMomentum,
    tau_pdg: int,
    stored_lab: FourMomentum,
) -> PiNuPolarimeterValidation:
    """Evaluate raw-KKMC agreement in the tau rest frame.

    The expected analyser is obtained through :func:`polarimetric_pi_nu`; the
    stored vector is validation input only and is never rescaled or normalized
    before the normalization and null-vector diagnostics are calculated.
    """
    ours_lab = polarimetric_pi_nu(tau, pion, tau_pdg)
    hstar_ours = boost_four_vector(ours_lab, tau, to_rest=True)
    hstar_kkmc = boost_four_vector(stored_lab, tau, to_rest=True)
    ours_norm = math.sqrt(
        hstar_ours.px * hstar_ours.px
        + hstar_ours.py * hstar_ours.py
        + hstar_ours.pz * hstar_ours.pz
    )
    kkmc_norm = math.sqrt(
        hstar_kkmc.px * hstar_kkmc.px
        + hstar_kkmc.py * hstar_kkmc.py
        + hstar_kkmc.pz * hstar_kkmc.pz
    )
    if ours_norm == 0.0 or kkmc_norm == 0.0:
        raise ValueError("polarimetric spatial direction must be non-zero")
    cosine = (
        hstar_ours.px * hstar_kkmc.px
        + hstar_ours.py * hstar_kkmc.py
        + hstar_ours.pz * hstar_kkmc.pz
    ) / (ours_norm * kkmc_norm)
    direction_angle = math.acos(max(-1.0, min(1.0, cosine)))
    tau_mass2 = (
        tau.energy * tau.energy
        - tau.px * tau.px
        - tau.py * tau.py
        - tau.pz * tau.pz
    )
    if tau_mass2 <= 0.0:
        raise ValueError("tau four-momentum must be timelike")
    return PiNuPolarimeterValidation(
        hstar_ours=hstar_ours,
        hstar_kkmc=hstar_kkmc,
        direction_angle=direction_angle,
        delta_ht=abs(hstar_kkmc.energy - 1.0),
        delta_norm=abs(kkmc_norm - 1.0),
        null_residual=abs(hstar_kkmc.energy * hstar_kkmc.energy - kkmc_norm * kkmc_norm),
        tau_gamma=tau.energy / math.sqrt(tau_mass2),
    )


def tau_pair_momentum(
    tau_minus: FourMomentum, tau_plus: FourMomentum,
) -> FourMomentum:
    """Return ``Q = p(tau-) + p(tau+)`` in the input frame."""
    return FourMomentum(
        tau_minus.px + tau_plus.px,
        tau_minus.py + tau_plus.py,
        tau_minus.pz + tau_plus.pz,
        tau_minus.energy + tau_plus.energy,
    )


def _unit_spatial(vector: FourMomentum) -> tuple[float, float, float]:
    magnitude = math.sqrt(vector.px**2 + vector.py**2 + vector.pz**2)
    if magnitude == 0.0:
        raise ValueError("spatial direction must be non-zero")
    return (vector.px / magnitude, vector.py / magnitude, vector.pz / magnitude)


def cos_theta_tau_minus(
    electron: FourMomentum, tau_minus: FourMomentum, tau_plus: FourMomentum,
) -> float:
    """Production angle from electron and tau- in the tau-pair rest frame."""
    pair = tau_pair_momentum(tau_minus, tau_plus)
    electron_pair = boost_four_vector(electron, pair, to_rest=True)
    tau_minus_pair = boost_four_vector(tau_minus, pair, to_rest=True)
    electron_direction = _unit_spatial(electron_pair)
    tau_direction = _unit_spatial(tau_minus_pair)
    cosine = sum(a * b for a, b in zip(electron_direction, tau_direction))
    if abs(cosine) > 1.0 + 1.0e-12:
        raise ValueError(f"unphysical cos(theta_tau)={cosine}")
    return max(-1.0, min(1.0, cosine))


def tau_minus_longitudinal_axis_in_rest(
    tau_minus: FourMomentum, tau_plus: FourMomentum,
) -> tuple[float, float, float]:
    """Transport the tau- helicity axis from the pair frame to its rest frame.

    In the pair rest frame the covariant longitudinal spin vector is
    ``s=(E_tau * p_hat / m_tau, |p_tau| / m_tau)`` in ``(spatial, time)``
    ordering. It is transported pair-rest -> input frame -> tau-rest so that
    it shares the exact final coordinates used for the pion rest-frame vector.
    """
    pair = tau_pair_momentum(tau_minus, tau_plus)
    tau_pair = boost_four_vector(tau_minus, pair, to_rest=True)
    tau_mass2 = tau_pair.energy**2 - tau_pair.px**2 - tau_pair.py**2 - tau_pair.pz**2
    if tau_mass2 <= 0.0:
        raise ValueError("tau four-momentum must be timelike")
    tau_mass = math.sqrt(tau_mass2)
    direction = _unit_spatial(tau_pair)
    momentum = math.sqrt(tau_pair.px**2 + tau_pair.py**2 + tau_pair.pz**2)
    spin_pair = FourMomentum(
        tau_pair.energy * direction[0] / tau_mass,
        tau_pair.energy * direction[1] / tau_mass,
        tau_pair.energy * direction[2] / tau_mass,
        momentum / tau_mass,
    )
    spin_input = boost_four_vector(spin_pair, pair, to_rest=False)
    spin_tau = boost_four_vector(spin_input, tau_minus, to_rest=True)
    return _unit_spatial(spin_tau)


def tau_minus_pi_nu_observables(
    electron: FourMomentum,
    tau_minus: FourMomentum,
    tau_plus: FourMomentum,
    pion_minus: FourMomentum,
) -> TauMinusPiNuObservables:
    """Compute daughters-only tau- production angle and pi-nu analyser."""
    pair = tau_pair_momentum(tau_minus, tau_plus)
    pair_mass2 = pair.energy**2 - pair.px**2 - pair.py**2 - pair.pz**2
    if pair_mass2 <= 0.0:
        raise ValueError("tau-pair four-momentum must be timelike")
    tau_pair = boost_four_vector(tau_minus, pair, to_rest=True)
    pion_tau = boost_four_vector(pion_minus, tau_minus, to_rest=True)
    pion_direction = _unit_spatial(pion_tau)
    longitudinal_axis = tau_minus_longitudinal_axis_in_rest(tau_minus, tau_plus)
    h_l = sum(a * b for a, b in zip(pion_direction, longitudinal_axis))
    if abs(h_l) > 1.0 + 1.0e-12:
        raise ValueError(f"unphysical h_L={h_l}")
    return TauMinusPiNuObservables(
        cos_theta_tau=cos_theta_tau_minus(electron, tau_minus, tau_plus),
        h_l=max(-1.0, min(1.0, h_l)),
        tau_pair_mass=math.sqrt(pair_mass2),
        tau_minus_energy_pair_frame=tau_pair.energy,
    )


def _object_index(obj) -> int:
    return int(obj.getObjectID().index)


def records_from_event(event) -> tuple[MCParticleRecord, ...]:
    """Materialize the stored EDM4hep MCParticle graph without interpretation."""
    result = []
    for index, particle in enumerate(event.get("MCParticles")):
        momentum = particle.getMomentum()
        result.append(MCParticleRecord(
            index=index,
            pdg=int(particle.getPDG()),
            generator_status=int(particle.getGeneratorStatus()),
            momentum=FourMomentum(
                float(momentum.x), float(momentum.y), float(momentum.z),
                float(particle.getEnergy()),
            ),
            parents=tuple(_object_index(parent) for parent in particle.getParents()),
            children=tuple(_object_index(child) for child in particle.getDaughters()),
        ))
    return tuple(result)


def records_from_hepmc_event(event) -> tuple[MCParticleRecord, ...]:
    """Adapt a raw pyhepmc event to the small common particle representation."""
    particles = tuple(event.particles)
    id_to_index = {int(particle.id): index for index, particle in enumerate(particles)}
    if len(id_to_index) != len(particles):
        raise ValueError("HepMC particle ids are not unique")

    def related_indices(vertex, relation: str) -> tuple[int, ...]:
        if vertex is None:
            return ()
        related = getattr(vertex, relation)
        return tuple(id_to_index[int(particle.id)] for particle in related)

    return tuple(
        MCParticleRecord(
            index=index,
            pdg=int(particle.pid),
            generator_status=int(particle.status),
            momentum=FourMomentum(
                float(particle.momentum.px),
                float(particle.momentum.py),
                float(particle.momentum.pz),
                float(particle.momentum.e),
            ),
            parents=related_indices(particle.production_vertex, "particles_in"),
            children=related_indices(particle.end_vertex, "particles_out"),
        )
        for index, particle in enumerate(particles)
    )


def records_from_stdhep_event(
    event, collection_name: str = "MCParticle",
) -> tuple[MCParticleRecord, ...]:
    """Adapt one pyLCIO StdHep event to the common particle representation."""
    collection = event.getCollection(collection_name)
    particles = tuple(
        collection.getElementAt(index)
        for index in range(collection.getNumberOfElements())
    )
    id_to_index = {int(particle.id()): index for index, particle in enumerate(particles)}
    if len(id_to_index) != len(particles):
        raise ValueError("StdHep MCParticle ids are not unique")

    def related_indices(related) -> tuple[int, ...]:
        indices = []
        for particle in related:
            identifier = int(particle.id())
            if identifier not in id_to_index:
                raise IndexError(f"StdHep relation points outside {collection_name}: {identifier}")
            indices.append(id_to_index[identifier])
        return tuple(indices)

    result = []
    for index, particle in enumerate(particles):
        momentum = particle.getMomentum()
        result.append(MCParticleRecord(
            index=index,
            pdg=int(particle.getPDG()),
            generator_status=int(particle.getGeneratorStatus()),
            momentum=FourMomentum(
                float(momentum[0]), float(momentum[1]), float(momentum[2]),
                float(particle.getEnergy()),
            ),
            parents=related_indices(particle.getParents()),
            children=related_indices(particle.getDaughters()),
        ))
    return tuple(result)


def read_kkmc_hepmc_tau_metadata(particle) -> KKMCTauMetadata:
    """Read raw-HepMC KKMC tau attributes for validation only."""
    if abs(int(particle.pid)) != 15:
        raise ValueError("KKMC metadata can only be requested for a tau")
    helicity = float(str(particle.attributes["approximateHelicity"]))
    polarimetric = tuple(
        float(value)
        for value in str(particle.attributes["polarimetricInLabFrame"]).split()
    )
    if len(polarimetric) != 4:
        raise ValueError("polarimetricInLabFrame must contain four values")
    return KKMCTauMetadata(int(particle.id), helicity, polarimetric)


def descendant_indices(particles: tuple[MCParticleRecord, ...], start: int) -> tuple[int, ...]:
    """Return unique stored descendants in deterministic index order."""
    pending = list(particles[int(start)].children)
    seen: set[int] = set()
    while pending:
        index = int(pending.pop())
        if index in seen:
            continue
        if not 0 <= index < len(particles):
            raise IndexError(f"daughter index outside MCParticles: {index}")
        seen.add(index)
        pending.extend(particles[index].children)
    return tuple(sorted(seen))


def find_beams(particles: tuple[MCParticleRecord, ...]) -> tuple[MCParticleRecord, MCParticleRecord]:
    """Return the unique stored parentless beam e- and e+."""
    electron = [p for p in particles if p.pdg == 11 and not p.parents]
    positron = [p for p in particles if p.pdg == -11 and not p.parents]
    if len(electron) != 1 or len(positron) != 1:
        raise ValueError(f"expected one parentless e-/e+, found {len(electron)}/{len(positron)}")
    return electron[0], positron[0]


def find_tau_branches(particles: tuple[MCParticleRecord, ...], pdg: int) -> tuple[TauBranch, ...]:
    """Find tau-copy chains using the charge-sensitive same-sign rule.

    A terminal tau is the last particle with PDG ``pdg`` whose direct daughters
    contain no particle with that exact PDG.  Multiple same-sign daughter copies
    are rejected rather than resolved heuristically.
    """
    if int(pdg) not in (15, -15):
        raise ValueError("tau PDG must be +15 or -15")
    roots = [
        particle.index for particle in particles
        if particle.pdg == int(pdg)
        and not any(0 <= parent < len(particles) and particles[parent].pdg == int(pdg)
                    for parent in particle.parents)
    ]
    branches = []
    claimed: set[int] = set()
    for root in sorted(roots):
        chain = [root]
        while True:
            current = particles[chain[-1]]
            copies = sorted(child for child in current.children
                            if 0 <= child < len(particles) and particles[child].pdg == int(pdg))
            if not copies:
                break
            if len(copies) != 1:
                raise ValueError(f"tau {current.index} has {len(copies)} same-sign tau daughters")
            if copies[0] in chain:
                raise ValueError("cycle in same-sign tau chain")
            chain.append(copies[0])
        overlap = claimed.intersection(chain)
        if overlap:
            raise ValueError(f"tau branches overlap at {sorted(overlap)}")
        claimed.update(chain)
        branches.append(TauBranch(int(pdg), tuple(chain)))
    return tuple(branches)


def find_tau_pair(particles: tuple[MCParticleRecord, ...]) -> tuple[TauBranch, TauBranch]:
    """Return the unique tau- and tau+ branches in an event."""
    minus = find_tau_branches(particles, 15)
    plus = find_tau_branches(particles, -15)
    if len(minus) != 1 or len(plus) != 1:
        raise ValueError(f"expected one tau-/tau+ branch, found {len(minus)}/{len(plus)}")
    return minus[0], plus[0]


def inspect_terminal_decay(
    particles: tuple[MCParticleRecord, ...], branch: TauBranch,
) -> CanonicalDecay:
    """Classify only an exact terminal ``pi nu`` decay; retain photons explicitly."""
    tau = particles[branch.terminal_index]
    daughters = tuple(tau.children)
    pdgs = tuple(particles[index].pdg for index in daughters)
    pion_pdg, neutrino_pdg = (-211, 16) if tau.pdg == 15 else (211, -16)
    pions = tuple(index for index in daughters if particles[index].pdg == pion_pdg)
    neutrinos = tuple(index for index in daughters if particles[index].pdg == neutrino_pdg)
    photons = tuple(index for index in daughters if particles[index].pdg == 22)
    clean = len(daughters) == 2 and len(pions) == 1 and len(neutrinos) == 1
    return CanonicalDecay(
        classification="pi_nu_clean" if clean else "other",
        terminal_tau_index=tau.index,
        daughter_indices=daughters,
        daughter_pdgs=pdgs,
        pion_index=pions[0] if len(pions) == 1 else None,
        neutrino_index=neutrinos[0] if len(neutrinos) == 1 else None,
        photon_indices=photons,
    )


def inspect_terminal_rho_decay(
    particles: tuple[MCParticleRecord, ...], branch: TauBranch,
) -> CanonicalRhoDecay:
    """Classify canonical exclusive ``pi+- pi0 nu`` final products.

    Intermediate resonances are recursively resolved.  Charged pions,
    neutral pions, tau neutrinos and photons are final canonical products;
    in particular a stored pi0 is retained rather than expanded to its
    photon daughters.  Photons directly attached to the terminal tau are
    recorded and make the decay radiative rather than clean.
    """
    tau = particles[branch.terminal_index]
    charged_pion_pdg, neutrino_pdg = (
        (-211, 16) if tau.pdg == 15 else (211, -16)
    )
    canonical_pdgs = {charged_pion_pdg, 111, neutrino_pdg, 22}
    direct_photons = tuple(
        index for index in tau.children if particles[index].pdg == 22
    )
    final_indices: list[int] = []
    visiting: set[int] = set()

    def resolve(index: int) -> None:
        if not 0 <= index < len(particles):
            raise IndexError(f"daughter index outside MCParticles: {index}")
        if index in visiting:
            raise ValueError("cycle while resolving terminal tau decay")
        particle = particles[index]
        if particle.pdg in canonical_pdgs or not particle.children:
            final_indices.append(index)
            return
        visiting.add(index)
        for child in particle.children:
            resolve(child)
        visiting.remove(index)

    for daughter in tau.children:
        resolve(daughter)
    final = tuple(final_indices)
    final_pdgs = tuple(particles[index].pdg for index in final)
    charged = tuple(
        index for index in final if particles[index].pdg == charged_pion_pdg
    )
    neutral = tuple(index for index in final if particles[index].pdg == 111)
    neutrinos = tuple(
        index for index in final if particles[index].pdg == neutrino_pdg
    )
    expected = sorted((charged_pion_pdg, 111, neutrino_pdg))
    clean_products = sorted(final_pdgs) == expected
    radiative_products = sorted(
        pdg for pdg in final_pdgs if pdg != 22
    ) == expected and any(pdg == 22 for pdg in final_pdgs)
    if clean_products and not direct_photons:
        classification = "rho_nu_clean"
    elif radiative_products and direct_photons:
        classification = "rho_nu_with_direct_photon"
    else:
        classification = "other"
    return CanonicalRhoDecay(
        classification=classification,
        terminal_tau_index=tau.index,
        final_indices=final,
        final_pdgs=final_pdgs,
        charged_pion_index=charged[0] if len(charged) == 1 else None,
        neutral_pion_index=neutral[0] if len(neutral) == 1 else None,
        neutrino_index=neutrinos[0] if len(neutrinos) == 1 else None,
        direct_photon_indices=direct_photons,
    )


def read_kkmc_tau_metadata(frame, terminal_tau: MCParticleRecord) -> KKMCTauMetadata:
    """Read preserved KKMC validation metadata for one EDM4hep tau.

    For the validated KKMC conversion, the generator HepMC block is the leading
    EDM4hep MCParticle block in identical order, hence ``HepMC id = index + 1``.
    These values are validation targets only; never use them to construct the
    common generator-independent polarimetric observable.
    """
    if abs(terminal_tau.pdg) != 15:
        raise ValueError("KKMC metadata can only be requested for a tau")
    hepmc_id = int(terminal_tau.index) + 1
    helicity = float(frame.get_parameter(f"approximateHelicity_{hepmc_id}"))
    polarimetric = tuple(
        float(value) for value in str(
            frame.get_parameter(f"polarimetricInLabFrame_{hepmc_id}")
        ).split()
    )
    if len(polarimetric) != 4:
        raise ValueError("polarimetricInLabFrame must contain four values")
    return KKMCTauMetadata(hepmc_id, helicity, polarimetric)
