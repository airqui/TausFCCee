from modules.fcc_tau_spin import FourMomentum, MCParticleRecord
from scripts.analysis.diagnose_tau_spin_raw_rec import (
    beam_beta_x,
    float32_storage_emulation,
    transformed,
)


def particle(index, pdg, momentum):
    return MCParticleRecord(index, pdg, 4, momentum, (), ())


def test_beam_derived_transform_recovers_common_x_boost():
    raw = (
        particle(0, 11, FourMomentum(0.0, 0.0, 45.6, 45.6)),
        particle(1, -11, FourMomentum(0.0, 0.0, -45.6, 45.6)),
    )
    beta = 0.015
    rec = tuple(
        particle(item.index, item.pdg, transformed(item.momentum, beta))
        for item in raw
    )
    observed = beam_beta_x(raw, rec)
    assert abs(observed - beta) < 1.0e-15
    assert transformed(raw[0].momentum, observed) == rec[0].momentum


def test_lcio_float_storage_emulation_preserves_on_shell_mass():
    source = (particle(0, 211, FourMomentum(1.2345678901, 2.0, 3.0, 4.0)),)
    stored = float32_storage_emulation(source)[0].momentum
    assert stored.px != source[0].momentum.px
    assert abs((stored.energy**2 - stored.px**2 - stored.py**2 - stored.pz**2)
               - (source[0].momentum.energy**2 - 1.2345678901**2 - 2.0**2 - 3.0**2)) < 1.0e-6
