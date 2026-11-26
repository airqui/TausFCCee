from types import SimpleNamespace

from modules.fcc_tau_spin import (
    find_tau_pair,
    inspect_terminal_decay,
    records_from_event,
)


class FakeMCParticle:
    def __init__(self, index, pdg, momentum):
        self._index = index
        self._pdg = pdg
        self._momentum = SimpleNamespace(
            x=momentum[0], y=momentum[1], z=momentum[2],
        )
        self._energy = momentum[3]
        self._parents = []
        self._daughters = []

    def getObjectID(self):
        return SimpleNamespace(index=self._index)

    def getPDG(self):
        return self._pdg

    def getGeneratorStatus(self):
        return 2

    def getMomentum(self):
        return self._momentum

    def getEnergy(self):
        return self._energy

    def getParents(self):
        return self._parents

    def getDaughters(self):
        return self._daughters


def test_edm4hep_adapter_preserves_mcparticle_graph_for_frozen_selection():
    tau_minus = FakeMCParticle(0, 15, (0.0, 0.0, 3.0, 3.5))
    pion = FakeMCParticle(1, -211, (0.2, 0.1, 1.0, 1.1))
    neutrino = FakeMCParticle(2, 16, (-0.2, -0.1, 2.0, 2.0))
    tau_plus = FakeMCParticle(3, -15, (0.0, 0.0, -3.0, 3.5))
    tau_minus._daughters = [pion, neutrino]
    pion._parents = [tau_minus]
    neutrino._parents = [tau_minus]
    event = SimpleNamespace(
        get=lambda name: (tau_minus, pion, neutrino, tau_plus)
        if name == "MCParticles" else (),
    )

    records = records_from_event(event)
    minus, _ = find_tau_pair(records)

    assert records[0].children == (1, 2)
    assert records[1].parents == (0,)
    assert inspect_terminal_decay(records, minus).classification == "pi_nu_clean"
