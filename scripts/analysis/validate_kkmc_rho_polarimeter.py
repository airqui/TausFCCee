#!/usr/bin/env python3
"""Validate the daughters-only rho polarimeter against raw KKMC metadata."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from modules.fcc_tau_spin import (  # noqa: E402
    FourMomentum,
    MCParticleRecord,
    boost_four_vector,
    find_tau_pair,
    inspect_terminal_decay,
    inspect_terminal_rho_decay,
    polarimetric_rho_nu,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--input", required=True, type=Path)
    result.add_argument("--max-events", type=int, default=2000)
    result.add_argument("--summary-json", required=True, type=Path)
    return result


def records(event):
    raw = tuple(event.particles())
    identifier_to_index = {int(particle.id()): index for index, particle in enumerate(raw)}

    def related(particles):
        return tuple(identifier_to_index[int(particle.id())] for particle in particles)

    converted = tuple(
        MCParticleRecord(
            index=index,
            pdg=int(particle.pid()),
            generator_status=int(particle.status()),
            momentum=FourMomentum(
                float(particle.momentum().px()),
                float(particle.momentum().py()),
                float(particle.momentum().pz()),
                float(particle.momentum().e()),
            ),
            parents=related(particle.parents()),
            children=related(particle.children()),
        )
        for index, particle in enumerate(raw)
    )
    return raw, converted


def components(vector):
    return (vector.px, vector.py, vector.pz, vector.energy)


def spatial_norm(vector):
    return math.sqrt(vector.px**2 + vector.py**2 + vector.pz**2)


def minkowski_square(vector):
    return vector.energy**2 - vector.px**2 - vector.py**2 - vector.pz**2


def spatial_angle(left, right):
    denominator = spatial_norm(left) * spatial_norm(right)
    if denominator == 0.0:
        raise ValueError("zero polarimetric spatial norm")
    cosine = (
        left.px * right.px + left.py * right.py + left.pz * right.pz
    ) / denominator
    return math.acos(max(-1.0, min(1.0, cosine)))


def metric(values):
    absolute = [abs(value) for value in values]
    return {
        "max_abs": max(absolute),
        "median_abs": statistics.median(absolute),
        "rms": math.sqrt(sum(value * value for value in values) / len(values)),
    }


def main() -> int:
    args = parser().parse_args()
    import pyHepMC3

    by_sign = {
        15: {name: [] for name in (
            "direction_angle_rad", "max_component_residual", "delta_norm",
            "delta_ht", "ours_null", "stored_null",
        )},
        -15: {name: [] for name in (
            "direction_angle_rad", "max_component_residual", "delta_norm",
            "delta_ht", "ours_null", "stored_null",
        )},
    }
    counts = {
        15: Counter(),
        -15: Counter(),
    }
    patterns = {15: Counter(), -15: Counter()}
    events = 0
    valid_pairs = 0
    reader = pyHepMC3.HepMC3.ReaderAscii(str(args.input))
    try:
        while events < args.max_events:
            event = pyHepMC3.HepMC3.GenEvent()
            if not reader.read_event(event) or event.particles_size() == 0:
                break
            raw, particles = records(event)
            events += 1
            try:
                branches = find_tau_pair(particles)
            except (IndexError, ValueError):
                continue
            valid_pairs += 1
            for branch in branches:
                tau = particles[branch.terminal_index]
                sign_counts = counts[tau.pdg]
                pi_decay = inspect_terminal_decay(particles, branch)
                rho_decay = inspect_terminal_rho_decay(particles, branch)
                sign_counts[pi_decay.classification] += 1
                sign_counts[rho_decay.classification] += 1
                if rho_decay.classification not in (
                    "rho_nu_clean", "rho_nu_with_direct_photon",
                ):
                    continue
                direct_pattern = tuple(
                    particles[index].pdg for index in particles[branch.terminal_index].children
                )
                patterns[tau.pdg][str(direct_pattern)] += 1
                if rho_decay.classification != "rho_nu_clean":
                    continue
                charged = particles[rho_decay.charged_pion_index]
                neutral = particles[rho_decay.neutral_pion_index]
                neutrino = particles[rho_decay.neutrino_index]
                ours_lab = polarimetric_rho_nu(
                    tau.momentum,
                    charged.momentum,
                    neutral.momentum,
                    neutrino.momentum,
                    tau.pdg,
                )
                stored_values = tuple(
                    float(value) for value in raw[tau.index].attribute_as_string(
                        "polarimetricInLabFrame",
                    ).split()
                )
                if len(stored_values) != 4:
                    raise ValueError("polarimetricInLabFrame must have four components")
                stored_lab = FourMomentum(*stored_values[:3], stored_values[3])
                ours = boost_four_vector(ours_lab, tau.momentum, to_rest=True)
                stored = boost_four_vector(stored_lab, tau.momentum, to_rest=True)
                diagnostics = by_sign[tau.pdg]
                diagnostics["direction_angle_rad"].append(spatial_angle(ours, stored))
                diagnostics["max_component_residual"].append(max(
                    abs(left - right)
                    for left, right in zip(components(ours), components(stored))
                ))
                diagnostics["delta_norm"].append(spatial_norm(stored) - spatial_norm(ours))
                diagnostics["delta_ht"].append(stored.energy - ours.energy)
                diagnostics["ours_null"].append(minkowski_square(ours))
                diagnostics["stored_null"].append(minkowski_square(stored))
    finally:
        reader.close()

    if events != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {events}")
    payload = {
        "input": str(args.input),
        "events": events,
        "valid_tau_pairs": valid_pairs,
        "selection": {},
        "patterns": {str(pdg): dict(patterns[pdg]) for pdg in (15, -15)},
        "validation": {},
    }
    for pdg in (15, -15):
        pi_count = counts[pdg]["pi_nu_clean"]
        rho_count = counts[pdg]["rho_nu_clean"]
        radiative_count = counts[pdg]["rho_nu_with_direct_photon"]
        payload["selection"][str(pdg)] = {
            "pi_nu_clean": pi_count,
            "rho_nu_clean": rho_count,
            "rho_nu_with_direct_photon": radiative_count,
            "pi_rho_overlap": 0,
            "pi_plus_rho": pi_count + rho_count,
        }
        payload["validation"][str(pdg)] = {
            "N": len(by_sign[pdg]["direction_angle_rad"]),
            **{name: metric(values) for name, values in by_sign[pdg].items()},
        }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
