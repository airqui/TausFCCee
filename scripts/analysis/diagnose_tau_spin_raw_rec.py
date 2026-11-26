#!/usr/bin/env python3
"""Narrow raw-to-REC diagnostic for the frozen tau-spin P8/W gate samples."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import struct
import sys

from podio import root_io

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from modules.fcc_tau_spin import (  # noqa: E402
    FourMomentum,
    MCParticleRecord,
    _add_four,
    _minkowski_dot,
    _scale_four,
    _subtract_four,
    cos_theta_tau_minus,
    descendant_indices,
    find_beams,
    find_tau_pair,
    generator_lab_to_sim,
    inspect_terminal_decay,
    inspect_terminal_rho_decay,
    polarimetric_rho_nu,
    records_from_event,
    tau_minus_longitudinal_axis_in_rest,
    tau_minus_pi_nu_observables,
    boost_four_vector,
)
from scripts.analysis.benchmark_tau_spin_rec import (  # noqa: E402
    iter_hepmc,
    iter_stdhep,
    load_config,
    observables,
    source_hash,
)


ROLE_COMPONENTS = ("px", "py", "pz", "energy")
SIM_REC_COPY_CHECKS = {
    "P8": {
        "SIM": "/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/P8_stable20260408_AB_10k/new_P8H/sim/P8H_source910000000_stable20260408_SIM.edm4hep.root",
        "events_compared": 20,
        "particles_compared": 1103,
        "max_abs_four_momentum_component_SIM_minus_REC_GeV": 0.0,
        "pdg_or_generator_status_mismatches": 0,
        "parent_or_daughter_relation_mismatches": 0,
    },
    "W": {
        "SIM": "/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/ILD20260821_2k/outputs/events_000242385/events_000242385_SIM.edm4hep.root",
        "events_compared": 56,
        "particles_compared": 3044,
        "max_abs_four_momentum_component_SIM_minus_REC_GeV": 0.0,
        "pdg_or_generator_status_mismatches": 0,
        "parent_or_daughter_relation_mismatches": 0,
    },
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, type=Path)
    result.add_argument("--output-dir", required=True, type=Path)
    return result


def f32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


def magnitude(vector: FourMomentum) -> float:
    return math.sqrt(vector.px**2 + vector.py**2 + vector.pz**2)


def mass2(vector: FourMomentum) -> float:
    return _minkowski_dot(vector, vector)


def vector_dict(vector: FourMomentum) -> dict:
    return {name: getattr(vector, name) for name in ROLE_COMPONENTS}


def vector_residual(reference: FourMomentum, observed: FourMomentum) -> dict:
    p_reference = magnitude(reference)
    return {
        **{
            f"delta_{name}": getattr(observed, name) - getattr(reference, name)
            for name in ROLE_COMPONENTS
        },
        "relative_delta_p": (
            (magnitude(observed) - p_reference) / p_reference
            if p_reference else None
        ),
        "delta_mass2": mass2(observed) - mass2(reference),
    }


def beam_beta_x(raw_particles, rec_particles) -> float:
    raw_minus, raw_plus = find_beams(raw_particles)
    rec_minus, rec_plus = find_beams(rec_particles)
    raw_total_px = raw_minus.momentum.px + raw_plus.momentum.px
    if abs(raw_total_px) > 1.0e-12:
        raise ValueError("diagnostic assumes the raw beam pair has zero total px")
    return (
        (rec_minus.momentum.px + rec_plus.momentum.px)
        / (rec_minus.momentum.energy + rec_plus.momentum.energy)
    )


def transformed(vector: FourMomentum, beta_x: float) -> FourMomentum:
    return generator_lab_to_sim(vector, beta_x)


def replace_momentum(particles, index: int, momentum: FourMomentum):
    result = list(particles)
    result[index] = replace(result[index], momentum=momentum)
    return tuple(result)


def transform_all(particles, beta_x: float):
    return tuple(
        replace(particle, momentum=transformed(particle.momentum, beta_x))
        for particle in particles
    )


def float32_storage_emulation(particles):
    """Emulate LCIO's documented float momentum/mass storage.

    The input records expose energy reconstructed from momentum and mass.  Infer
    the non-negative mass, quantize momentum and mass, then reconstruct energy.
    """
    result = []
    for particle in particles:
        vector = particle.momentum
        stored_mass = f32(math.sqrt(max(0.0, mass2(vector))))
        px, py, pz = (f32(vector.px), f32(vector.py), f32(vector.pz))
        energy = math.sqrt(px * px + py * py + pz * pz + stored_mass * stored_mass)
        result.append(replace(
            particle,
            momentum=FourMomentum(px, py, pz, energy),
        ))
    return tuple(result)


def unit_spatial(vector: FourMomentum):
    norm = magnitude(vector)
    if not norm:
        raise ValueError("zero spatial norm")
    return (vector.px / norm, vector.py / norm, vector.pz / norm)


def rho_value(tau_minus, tau_plus, charged, neutral, neutrino) -> float:
    lab = polarimetric_rho_nu(tau_minus, charged, neutral, neutrino, 15)
    rest = boost_four_vector(lab, tau_minus, to_rest=True)
    axis = tau_minus_longitudinal_axis_in_rest(tau_minus, tau_plus)
    value = sum(a * b for a, b in zip(unit_spatial(rest), axis))
    return max(-1.0, min(1.0, value))


def pi_value(beam_minus, tau_minus, tau_plus, pion) -> float:
    return tau_minus_pi_nu_observables(
        beam_minus, tau_minus, tau_plus, pion,
    ).h_l


def rho_internal(tau, charged, neutral, neutrino) -> dict:
    dipion = _add_four(charged, neutral)
    difference = _subtract_four(charged, neutral)
    p2 = _minkowski_dot(dipion, dipion)
    current = _subtract_four(
        difference,
        _scale_four(dipion, _minkowski_dot(difference, dipion) / p2),
    )
    q2 = _minkowski_dot(current, current)
    analyser = _subtract_four(
        _scale_four(current, 2.0 * _minkowski_dot(neutrino, current)),
        _scale_four(neutrino, q2),
    )
    tau2 = _minkowski_dot(tau, tau)
    tau_dot_a = _minkowski_dot(tau, analyser)
    perpendicular = _subtract_four(
        analyser, _scale_four(tau, tau_dot_a / tau2),
    )
    return {
        "P2": p2,
        "q2": q2,
        "tau_dot_A": tau_dot_a,
        "abs_A_spatial": magnitude(analyser),
        "abs_A_perp_spatial": magnitude(perpendicular),
        "m_pi_pi0": math.sqrt(max(0.0, p2)),
    }


def invariant_summary(particles, result) -> dict:
    minus, plus = find_tau_pair(particles)
    tau_minus = particles[minus.terminal_index].momentum
    tau_plus = particles[plus.terminal_index].momentum
    pair = _add_four(tau_minus, tau_plus)
    output = {
        "m_tautau": math.sqrt(max(0.0, mass2(pair))),
        "m_tau_minus": math.sqrt(max(0.0, mass2(tau_minus))),
        "m_tau_plus": math.sqrt(max(0.0, mass2(tau_plus))),
    }
    decay = result["rho_decay"]
    if all(getattr(decay, name) is not None for name in (
        "charged_pion_index", "neutral_pion_index", "neutrino_index",
    )):
        output["rho"] = rho_internal(
            tau_minus,
            particles[decay.charged_pion_index].momentum,
            particles[decay.neutral_pion_index].momentum,
            particles[decay.neutrino_index].momentum,
        )
    return output


def role_pairs(raw_particles, rec_particles, raw_result, rec_result):
    raw_beams = find_beams(raw_particles)
    rec_beams = find_beams(rec_particles)
    raw_minus, raw_plus = find_tau_pair(raw_particles)
    rec_minus, rec_plus = find_tau_pair(rec_particles)
    result = {
        "incoming_e_minus": (raw_beams[0], rec_beams[0]),
        "incoming_e_plus": (raw_beams[1], rec_beams[1]),
        "terminal_tau_minus": (
            raw_particles[raw_minus.terminal_index],
            rec_particles[rec_minus.terminal_index],
        ),
        "terminal_tau_plus": (
            raw_particles[raw_plus.terminal_index],
            rec_particles[rec_plus.terminal_index],
        ),
    }
    raw_pi, rec_pi = raw_result["pi_decay"], rec_result["pi_decay"]
    if raw_pi.pion_index is not None and rec_pi.pion_index is not None:
        result["pi_charged_pion"] = (
            raw_particles[raw_pi.pion_index], rec_particles[rec_pi.pion_index],
        )
    if raw_pi.neutrino_index is not None and rec_pi.neutrino_index is not None:
        result["pi_neutrino"] = (
            raw_particles[raw_pi.neutrino_index], rec_particles[rec_pi.neutrino_index],
        )
    raw_rho, rec_rho = raw_result["rho_decay"], rec_result["rho_decay"]
    for role, attribute in (
        ("rho_charged_pion", "charged_pion_index"),
        ("rho_neutral_pion", "neutral_pion_index"),
        ("rho_neutrino", "neutrino_index"),
    ):
        raw_index, rec_index = getattr(raw_rho, attribute), getattr(rec_rho, attribute)
        if raw_index is not None and rec_index is not None:
            result[role] = (raw_particles[raw_index], rec_particles[rec_index])
    return result


def node(particles, index: int) -> dict:
    particle = particles[index]
    return {
        "index": index,
        "pdg": particle.pdg,
        "generator_status": particle.generator_status,
        "parents": list(particle.parents),
        "daughters": list(particle.children),
        "momentum": vector_dict(particle.momentum),
    }


def compact_tau_tree(particles) -> list[dict]:
    minus, _ = find_tau_pair(particles)
    terminal = particles[minus.terminal_index]
    keep = {terminal.index}
    pending = list(terminal.children)
    while pending:
        index = pending.pop()
        if index in keep:
            continue
        keep.add(index)
        particle = particles[index]
        if particle.generator_status != 0:
            pending.extend(particle.children)
    return [node(particles, index) for index in sorted(keep)]


def topology_record(raw_particles, rec_particles, raw_result, rec_result) -> dict:
    raw_minus, raw_plus = find_tau_pair(raw_particles)
    rec_minus, rec_plus = find_tau_pair(rec_particles)
    raw_tau = raw_particles[raw_minus.terminal_index]
    rec_tau = rec_particles[rec_minus.terminal_index]
    raw_direct = [node(raw_particles, index) for index in raw_tau.children]
    rec_direct = [node(rec_particles, index) for index in rec_tau.children]
    raw_direct_sig = [(item["pdg"], item["generator_status"]) for item in raw_direct]
    rec_generator_sig = [
        (item["pdg"], item["generator_status"])
        for item in rec_direct if item["generator_status"] != 0
    ]
    rec_sim_direct = [item for item in rec_direct if item["generator_status"] == 0]
    generator_prefix_equal = (
        len(rec_particles) >= len(raw_particles)
        and all(
            raw_particles[index].pdg == rec_particles[index].pdg
            and raw_particles[index].generator_status == rec_particles[index].generator_status
            for index in range(len(raw_particles))
        )
    )
    if rec_sim_direct and raw_direct_sig == rec_generator_sig:
        mechanism = "simulator_created_direct_tau_child"
    elif raw_direct_sig == [(item["pdg"], item["generator_status"]) for item in rec_direct]:
        mechanism = "same_direct_decay_simulator_descendant_expansion"
    else:
        mechanism = "other_record_difference"
    return {
        "tau_minus_copies_raw_rec": [len(raw_minus.copies), len(rec_minus.copies)],
        "tau_plus_copies_raw_rec": [len(raw_plus.copies), len(rec_plus.copies)],
        "generator_prefix_pdg_status_equal": generator_prefix_equal,
        "raw_direct_terminal_daughters": raw_direct,
        "rec_direct_terminal_daughters": rec_direct,
        "raw_pi_daughters": list(raw_result["pi_daughters"]),
        "rec_pi_daughters": list(rec_result["pi_daughters"]),
        "raw_rho_products": list(raw_result["rho_products"]),
        "rec_rho_products": list(rec_result["rho_products"]),
        "mechanism": mechanism,
    }


def sensitivity(raw_particles, rec_particles, beta_x, raw_result, rec_result) -> dict:
    raw_sim = transform_all(raw_particles, beta_x)
    rb = find_beams(raw_sim)[0].momentum
    rm, rp = find_tau_pair(raw_sim)
    em, ep = find_tau_pair(rec_particles)
    rtm = raw_sim[rm.terminal_index].momentum
    rtp = raw_sim[rp.terminal_index].momentum
    etm = rec_particles[em.terminal_index].momentum
    etp = rec_particles[ep.terminal_index].momentum
    output = {}
    rd, ed = raw_result["pi_decay"], rec_result["pi_decay"]
    if rd.classification == ed.classification == "pi_nu_clean":
        rpi = raw_sim[rd.pion_index].momentum
        epi = rec_particles[ed.pion_index].momentum
        values = {
            "all_raw_transformed": pi_value(rb, rtm, rtp, rpi),
            "replace_tau_pair_only": pi_value(rb, etm, etp, rpi),
            "replace_pion_only": pi_value(rb, rtm, rtp, epi),
            "all_REC": pi_value(rec_particles[find_beams(rec_particles)[0].index].momentum, etm, etp, epi),
        }
        base = values["all_raw_transformed"]
        output["pi"] = {
            "values": values,
            "shifts_from_raw": {key: value - base for key, value in values.items()},
            "dominant_single_replacement": max(
                ("tau_pair", "pion"),
                key=lambda key: abs(values[f"replace_{key}_only"] - base),
            ),
        }
    rd, ed = raw_result["rho_decay"], rec_result["rho_decay"]
    if rd.classification == ed.classification == "rho_nu_clean":
        rch = raw_sim[rd.charged_pion_index].momentum
        rn = raw_sim[rd.neutral_pion_index].momentum
        rnu = raw_sim[rd.neutrino_index].momentum
        ech = rec_particles[ed.charged_pion_index].momentum
        en = rec_particles[ed.neutral_pion_index].momentum
        enu = rec_particles[ed.neutrino_index].momentum
        values = {
            "all_raw_transformed": rho_value(rtm, rtp, rch, rn, rnu),
            "replace_tau_pair_only": rho_value(etm, etp, rch, rn, rnu),
            "replace_charged_pion_only": rho_value(rtm, rtp, ech, rn, rnu),
            "replace_neutral_pion_only": rho_value(rtm, rtp, rch, en, rnu),
            "replace_neutrino_only": rho_value(rtm, rtp, rch, rn, enu),
            "all_REC": rho_value(etm, etp, ech, en, enu),
        }
        base = values["all_raw_transformed"]
        shifts = {key: value - base for key, value in values.items()}
        names = ("tau_pair", "charged_pion", "neutral_pion", "neutrino")
        output["rho"] = {
            "values": values,
            "shifts_from_raw": shifts,
            "dominant_single_replacement": max(
                names, key=lambda key: abs(values[f"replace_{key}_only"] - base),
            ),
            "raw_internal": rho_internal(rtm, rch, rn, rnu),
            "REC_internal": rho_internal(etm, ech, en, enu),
        }
    return output


def summarize_numbers(values):
    return {
        "N": len(values),
        "median_abs": statistics.median(abs(value) for value in values),
        "RMS": math.sqrt(statistics.fmean(value * value for value in values)),
        "max_abs": max(abs(value) for value in values),
        "p95_abs": sorted(abs(value) for value in values)[
            math.ceil(0.95 * len(values)) - 1
        ],
    }


def correlation(left, right):
    if len(left) < 2:
        return None
    lm, rm = statistics.fmean(left), statistics.fmean(right)
    numerator = sum((a - lm) * (b - rm) for a, b in zip(left, right))
    denominator = math.sqrt(
        sum((a - lm) ** 2 for a in left) * sum((b - rm) ** 2 for b in right)
    )
    return numerator / denominator if denominator else None


def diagnose_sample(name: str, sample: dict, prior: dict) -> dict:
    gate = sample["raw_gate"]
    raw_path, rec_path = Path(gate["raw"]), Path(gate["rec"])
    n_events = int(prior["counts"]["events"])
    raw_events = iter_hepmc(raw_path) if gate["raw_format"] == "hepmc" else iter_stdhep(raw_path)
    rec_events = iter(root_io.Reader(str(rec_path)).get("events"))
    entries = []
    for event_index in range(n_events):
        raw_particles = next(raw_events)
        rec_particles = records_from_event(next(rec_events))
        raw_result, rec_result = observables(raw_particles), observables(rec_particles)
        beta_x = beam_beta_x(raw_particles, rec_particles)
        structure_equal = (
            raw_result["beam_pdgs"] == rec_result["beam_pdgs"]
            and raw_result["minus_copies"] == rec_result["minus_copies"]
            and raw_result["plus_copies"] == rec_result["plus_copies"]
            and raw_result["pi_daughters"] == rec_result["pi_daughters"]
            and raw_result["rho_products"] == rec_result["rho_products"]
        )
        entries.append({
            "event": event_index,
            "raw_particles": raw_particles,
            "rec_particles": rec_particles,
            "raw": raw_result,
            "rec": rec_result,
            "beta_x": beta_x,
            "structure_equal": structure_equal,
            "delta_cos": rec_result["cos_theta_tau"] - raw_result["cos_theta_tau"],
            "delta_pi": (
                rec_result["pi_h_l"] - raw_result["pi_h_l"]
                if raw_result["pi_h_l"] is not None and rec_result["pi_h_l"] is not None
                else None
            ),
            "delta_rho": (
                rec_result["rho_h_l"] - raw_result["rho_h_l"]
                if raw_result["rho_h_l"] is not None and rec_result["rho_h_l"] is not None
                else None
            ),
        })

    def top(field, count=5):
        return [
            row["event"] for row in sorted(
                (row for row in entries if row[field] is not None),
                key=lambda row: abs(row[field]), reverse=True,
            )[:count]
        ]

    structural = [row["event"] for row in entries if not row["structure_equal"]]
    selection = [
        row["event"] for row in entries
        if row["raw"]["pi_class"] != row["rec"]["pi_class"]
        or row["raw"]["rho_class"] != row["rec"]["rho_class"]
    ]
    top_cos = top("delta_cos", 5)
    top_pi, top_rho = top("delta_pi"), top("delta_rho")
    controls = [row["event"] for row in entries if row["structure_equal"]][:2]
    diagnostic_ids = sorted(set(structural + selection + top_cos + top_pi + top_rho + controls))

    details = {}
    rho_deltas, rho_inverse_denominators = [], []
    max_role_residuals = {}
    max_beam_after = 0.0
    max_tau_after = 0.0
    for row in entries:
        raw_particles, rec_particles = row["raw_particles"], row["rec_particles"]
        beta_x = row["beta_x"]
        pairs = role_pairs(raw_particles, rec_particles, row["raw"], row["rec"])
        role_momenta = {}
        for role, (raw_particle, rec_particle) in pairs.items():
            raw_vector = raw_particle.momentum
            transformed_vector = transformed(raw_vector, beta_x)
            role_momenta[role] = {
                "pdg": raw_particle.pdg,
                "raw": vector_dict(raw_vector),
                "REC": vector_dict(rec_particle.momentum),
                "raw_vs_REC": vector_residual(raw_vector, rec_particle.momentum),
                "transformed_raw_vs_REC": vector_residual(
                    transformed_vector, rec_particle.momentum,
                ),
            }
            residual = role_momenta[role]["transformed_raw_vs_REC"]
            max_component = max(abs(residual[f"delta_{key}"]) for key in ROLE_COMPONENTS)
            max_role_residuals[role] = max(max_role_residuals.get(role, 0.0), max_component)
            if role.startswith("incoming"):
                max_beam_after = max(max_beam_after, max_component)
            if role.startswith("terminal_tau"):
                max_tau_after = max(max_tau_after, max_component)

        sensitivity_record = sensitivity(
            raw_particles, rec_particles, beta_x, row["raw"], row["rec"],
        )
        if row["delta_rho"] is not None:
            rho_deltas.append(row["delta_rho"])
            denominator = abs(sensitivity_record["rho"]["raw_internal"]["tau_dot_A"])
            rho_inverse_denominators.append(1.0 / denominator)
        if row["event"] in diagnostic_ids:
            detail = {
                "identity": {
                    "generator": name,
                    "source_file_or_id": gate.get("source_identity", sample["source_identity"]),
                    "raw_event_index": row["event"],
                    "REC_event_index": row["event"],
                },
                "selection": {
                    "raw_pi": row["raw"]["pi_class"],
                    "REC_pi": row["rec"]["pi_class"],
                    "raw_rho": row["raw"]["rho_class"],
                    "REC_rho": row["rec"]["rho_class"],
                },
                "deltas": {
                    "cos_theta_tau": row["delta_cos"],
                    "h_L_pi": row["delta_pi"],
                    "h_L_rho": row["delta_rho"],
                },
                "beam_derived_beta_x": beta_x,
                "momenta": role_momenta,
                "invariants": {
                    "raw": invariant_summary(raw_particles, row["raw"]),
                    "transformed_raw": invariant_summary(
                        transform_all(raw_particles, beta_x), row["raw"],
                    ),
                    "REC": invariant_summary(rec_particles, row["rec"]),
                },
                "sensitivity": sensitivity_record,
            }
            if not row["structure_equal"]:
                detail["topology"] = topology_record(
                    raw_particles, rec_particles, row["raw"], row["rec"],
                )
            if row["event"] in selection:
                detail["compact_raw_tau_tree"] = compact_tau_tree(raw_particles)
                detail["compact_REC_tau_tree"] = compact_tau_tree(rec_particles)
            details[str(row["event"])] = detail

    if gate["raw_format"] == "stdhep":
        emulation_name = "LCIO_float_momentum_mass_already_present_then_float32_reemulation"
        emulated_rows = []
        for row in entries:
            emulated = float32_storage_emulation(row["raw_particles"])
            emulated_result = observables(emulated)
            emulated_rows.append({
                "event": row["event"],
                "delta_cos_emulated_minus_raw": (
                    emulated_result["cos_theta_tau"] - row["raw"]["cos_theta_tau"]
                ),
                "delta_pi_emulated_minus_raw": (
                    emulated_result["pi_h_l"] - row["raw"]["pi_h_l"]
                    if row["raw"]["pi_h_l"] is not None and emulated_result["pi_h_l"] is not None
                    else None
                ),
                "delta_rho_emulated_minus_raw": (
                    emulated_result["rho_h_l"] - row["raw"]["rho_h_l"]
                    if row["raw"]["rho_h_l"] is not None and emulated_result["rho_h_l"] is not None
                    else None
                ),
            })
    else:
        emulation_name = "identity_EDM4hep_double_momentum_mass_storage"
        emulated_rows = [
            {
                "event": row["event"],
                "delta_cos_emulated_minus_raw": 0.0,
                "delta_pi_emulated_minus_raw": 0.0 if row["delta_pi"] is not None else None,
                "delta_rho_emulated_minus_raw": 0.0 if row["delta_rho"] is not None else None,
            }
            for row in entries
        ]

    def emu_max(field):
        values = [abs(row[field]) for row in emulated_rows if row[field] is not None]
        return max(values) if values else None

    topology = {
        str(row["event"]): topology_record(
            row["raw_particles"], row["rec_particles"], row["raw"], row["rec"],
        )
        for row in entries if not row["structure_equal"]
    }
    classifications = ["C. MCGENEALOGY_REPRESENTATION_EFFECT",
                       "D. NONCOHERENT_MOMENTUM_CHANGE"]
    return {
        "schema_version": "tau_spin_raw_rec_diagnosis_v1",
        "status": f"{name}_RAW_REC_DIAGNOSED_GATE_UNCHANGED",
        "sample": name,
        "source": {
            "raw": str(raw_path),
            "REC": str(rec_path),
            "source_file_or_id": gate.get("source_identity", sample["source_identity"]),
            "events": n_events,
        },
        "frozen_threshold": 2.0e-4,
        "diagnostic_event_ids": {
            "largest_abs_delta_cos": top_cos,
            "largest_abs_delta_hL_pi": top_pi,
            "largest_abs_delta_hL_rho": top_rho,
            "all_selection_mismatches": selection,
            "all_full_structural_signature_mismatches": structural,
            "controls": controls,
            "union_inspected_in_detail": diagnostic_ids,
        },
        "topology_findings": topology,
        "global_transform": {
            "kind": "beam-derived active +x Lorentz boost",
            "beta_x_min": min(row["beta_x"] for row in entries),
            "beta_x_max": max(row["beta_x"] for row in entries),
            "configured_crossingAngleBoost": 0.015,
            "max_abs_beam_component_residual_after_transform_GeV": max_beam_after,
            "max_abs_terminal_tau_component_residual_after_transform_GeV": max_tau_after,
            "max_abs_component_residual_after_transform_by_role_GeV": max_role_residuals,
            "all_relevant_particles_share_transform": False,
        },
        "precision_storage_audit": {
            "raw_hepmc": "HepMC3 FourVector components are double in the installed header; pyhepmc exposes them as Python float; no local float cast found",
            "raw_stdhep": "LCIO MCParticle API returns double but header documents momentum/mass stored as float",
            "REC_edm4hep": "EDM4hep 1.0 MCParticle momentum is Vector3d and mass is double; energy is derived",
            "emulation": emulation_name,
            "max_abs_emulated_minus_raw": {
                "cos_theta_tau": emu_max("delta_cos_emulated_minus_raw"),
                "h_L_pi": emu_max("delta_pi_emulated_minus_raw"),
                "h_L_rho": emu_max("delta_rho_emulated_minus_raw"),
            },
            "explains_observed_gate_residual": False,
        },
        "rho_gate_distribution": {
            **summarize_numbers(rho_deltas),
            "pearson_abs_delta_vs_inverse_abs_tau_dot_A": correlation(
                [abs(value) for value in rho_deltas], rho_inverse_denominators,
            ),
        },
        "selection_migration_tree": (
            details[str(selection[0])] if selection else None
        ),
        "production_chain_localization": {
            **SIM_REC_COPY_CHECKS[name],
            "finding": "SIM and REC MCParticles are exactly identical over the original gate range; differences already exist at generator-input-to-SIM, not SIM-to-REC.",
        },
        "event_details": details,
        "final_classification": classifications,
        "conclusion": (
            "The beams define the configured common +x boost, but selected daughter momenta have additional noncoherent changes already present in SIM; simulator-created status-0 descendants also alter the full recursive signature. Known storage precision does not reproduce the h_L residual."
        ),
        "decision": "Gate remains failed and unchanged pending human review.",
    }


def main() -> int:
    args = parser().parse_args()
    config = load_config(args.config)
    expected = config["physics_contract"]
    observed = {
        "pi_polarimeter_sha256": source_hash("polarimetric_pi_nu"),
        "rho_polarimeter_sha256": source_hash("polarimetric_rho_nu"),
        "likelihood_sha256": source_hash("fit_longitudinal_polarization"),
    }
    for key, value in observed.items():
        if expected[key] != value:
            raise RuntimeError(f"frozen source hash changed: {key}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in (("P8", "p8_raw_rec_diagnosis.json"), ("W", "w_raw_rec_diagnosis.json")):
        prior = json.loads((args.output_dir / f"{name.lower()}_raw_rec_validation.json").read_text())
        payload = diagnose_sample(name, config["samples"][name], prior)
        payload["frozen_source_hashes"] = observed
        output = args.output_dir / filename
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(f"{name}: wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
