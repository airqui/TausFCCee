#!/usr/bin/env python3
"""Freeze the common pi/rho longitudinal-polarization likelihood on KKMC."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
    cos_theta_tau_minus,
    find_beams,
    find_tau_pair,
    fit_longitudinal_polarization,
    inspect_terminal_decay,
    inspect_terminal_rho_decay,
    polarimetric_rho_nu,
    tau_minus_longitudinal_axis_in_rest,
    tau_minus_pi_nu_observables,
)


BIN_EDGES = (-1.0, -0.5, 0.0, 0.5, 1.0)
BIN_LABELS = ("[-1,-0.5)", "[-0.5,0)", "[0,0.5)", "[0.5,1]")
FROZEN_PI = {
    "[-1,-0.5)": (-0.281055, 0.201784),
    "[-0.5,0)": (-0.376159, 0.236802),
    "[0,0.5)": (-0.286196, 0.295381),
    "[0.5,1]": (-0.437346, 0.207872),
    "inclusive": (-0.351934, 0.113870),
}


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


def bin_index(value: float) -> int:
    for index in range(4):
        if BIN_EDGES[index] <= value < BIN_EDGES[index + 1]:
            return index
    if value == BIN_EDGES[-1]:
        return 3
    raise ValueError(f"cos(theta_tau) outside frozen bins: {value}")


def unit_spatial(vector: FourMomentum) -> tuple[float, float, float]:
    norm = math.sqrt(vector.px**2 + vector.py**2 + vector.pz**2)
    if norm == 0.0:
        raise ValueError("zero polarimetric spatial norm")
    return (vector.px / norm, vector.py / norm, vector.pz / norm)


def project_direction(vector: FourMomentum, axis: tuple[float, float, float]) -> float:
    value = sum(left * right for left, right in zip(unit_spatial(vector), axis))
    if abs(value) > 1.0 + 1.0e-12:
        raise ValueError(f"unphysical h_L={value}")
    return max(-1.0, min(1.0, value))


def old_pi_summary(values):
    count = len(values)
    mean = statistics.fmean(values)
    error = 3.0 * statistics.stdev(values) / math.sqrt(count)
    return {"N": count, "mean_h_l": mean, "P_3mean": 3.0 * mean, "stat": error}


def fit_summary(values):
    fit = fit_longitudinal_polarization(values)
    return {
        **asdict(fit),
        "err_low": fit.p_hat - fit.interval_low,
        "err_high": fit.interval_high - fit.p_hat,
        "mean_h_l": statistics.fmean(values),
        "h_l_min": min(values),
        "h_l_max": max(values),
    }


def main() -> int:
    args = parser().parse_args()
    import pyHepMC3

    pi_bins = [[] for _ in range(4)]
    rho_bins = [[] for _ in range(4)]
    rho_metadata_bins = [[] for _ in range(4)]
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
                beam_minus, _ = find_beams(particles)
                tau_minus_branch, tau_plus_branch = find_tau_pair(particles)
            except (IndexError, ValueError):
                continue
            valid_pairs += 1
            tau_minus = particles[tau_minus_branch.terminal_index]
            tau_plus = particles[tau_plus_branch.terminal_index]
            cosine = cos_theta_tau_minus(
                beam_minus.momentum, tau_minus.momentum, tau_plus.momentum,
            )
            index = bin_index(cosine)

            pi_decay = inspect_terminal_decay(particles, tau_minus_branch)
            if pi_decay.classification == "pi_nu_clean":
                observables = tau_minus_pi_nu_observables(
                    beam_minus.momentum,
                    tau_minus.momentum,
                    tau_plus.momentum,
                    particles[pi_decay.pion_index].momentum,
                )
                if abs(observables.cos_theta_tau - cosine) > 1.0e-12:
                    raise ValueError("pi observable uses a different production-angle frame")
                pi_bins[index].append(observables.h_l)

            rho_decay = inspect_terminal_rho_decay(particles, tau_minus_branch)
            if rho_decay.classification == "rho_nu_clean":
                daughters_h_lab = polarimetric_rho_nu(
                    tau_minus.momentum,
                    particles[rho_decay.charged_pion_index].momentum,
                    particles[rho_decay.neutral_pion_index].momentum,
                    particles[rho_decay.neutrino_index].momentum,
                    tau_minus.pdg,
                )
                axis = tau_minus_longitudinal_axis_in_rest(
                    tau_minus.momentum, tau_plus.momentum,
                )
                daughters_h_rest = boost_four_vector(
                    daughters_h_lab, tau_minus.momentum, to_rest=True,
                )
                rho_bins[index].append(project_direction(daughters_h_rest, axis))

                stored = tuple(
                    float(value) for value in raw[tau_minus.index].attribute_as_string(
                        "polarimetricInLabFrame",
                    ).split()
                )
                if len(stored) != 4:
                    raise ValueError("polarimetricInLabFrame must have four components")
                stored_rest = boost_four_vector(
                    FourMomentum(*stored[:3], stored[3]),
                    tau_minus.momentum,
                    to_rest=True,
                )
                rho_metadata_bins[index].append(project_direction(stored_rest, axis))
    finally:
        reader.close()

    if events != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {events}")

    pi_all = [value for values in pi_bins for value in values]
    rho_all = [value for values in rho_bins for value in values]
    metadata_all = [value for values in rho_metadata_bins for value in values]
    if len(pi_all) != 223 or len(rho_all) != 455:
        raise ValueError(
            f"frozen selection count mismatch: pi={len(pi_all)}, rho={len(rho_all)}"
        )

    payload = {
        "input": str(args.input),
        "events": events,
        "valid_tau_pairs": valid_pairs,
        "bin_edges": BIN_EDGES,
        "likelihood": "sum_i log(1 + P_L * h_L_i), -1 <= P_L <= 1",
        "pi": {},
        "rho": {},
        "combined": {},
        "rho_metadata_validation_only": {},
    }
    for index, label in enumerate(BIN_LABELS):
        combined = pi_bins[index] + rho_bins[index]
        payload["pi"][label] = {
            "old": old_pi_summary(pi_bins[index]),
            "frozen_reference": {
                "P_3mean": FROZEN_PI[label][0], "stat": FROZEN_PI[label][1],
            },
            "mle": fit_summary(pi_bins[index]),
        }
        payload["rho"][label] = fit_summary(rho_bins[index])
        payload["combined"][label] = {
            "N_pi": len(pi_bins[index]),
            "N_rho": len(rho_bins[index]),
            "N_total": len(combined),
            "mle": fit_summary(combined),
        }
        payload["rho_metadata_validation_only"][label] = fit_summary(
            rho_metadata_bins[index],
        )

    payload["pi"]["inclusive"] = {
        "old": old_pi_summary(pi_all),
        "frozen_reference": {
            "P_3mean": FROZEN_PI["inclusive"][0],
            "stat": FROZEN_PI["inclusive"][1],
        },
        "mle": fit_summary(pi_all),
    }
    payload["rho"]["inclusive"] = fit_summary(rho_all)
    payload["combined"]["inclusive"] = {
        "N_pi": len(pi_all),
        "N_rho": len(rho_all),
        "N_total": len(pi_all) + len(rho_all),
        "mle": fit_summary(pi_all + rho_all),
    }
    payload["rho_metadata_validation_only"]["inclusive"] = fit_summary(metadata_all)

    pi_fit = payload["pi"]["inclusive"]["mle"]
    rho_fit = payload["rho"]["inclusive"]
    pi_sigma = 0.5 * (pi_fit["err_low"] + pi_fit["err_high"])
    rho_sigma = 0.5 * (rho_fit["err_low"] + rho_fit["err_high"])
    delta = pi_fit["p_hat"] - rho_fit["p_hat"]
    payload["channel_consistency"] = {
        "delta_P_pi_minus_rho": delta,
        "approx_sigma": math.sqrt(pi_sigma**2 + rho_sigma**2),
        "approx_abs_z": abs(delta) / math.sqrt(pi_sigma**2 + rho_sigma**2),
    }
    metadata_fit = payload["rho_metadata_validation_only"]["inclusive"]
    payload["metadata_crosscheck"] = {
        "delta_P_daughters_minus_metadata": rho_fit["p_hat"] - metadata_fit["p_hat"],
        "max_abs_delta_h_l": max(
            abs(left - right) for left, right in zip(rho_all, metadata_all)
        ),
        "median_abs_delta_h_l": statistics.median(
            abs(left - right) for left, right in zip(rho_all, metadata_all)
        ),
    }

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
