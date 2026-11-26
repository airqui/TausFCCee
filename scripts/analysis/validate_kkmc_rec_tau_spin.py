#!/usr/bin/env python3
"""Validate frozen KKMC tau-spin observables in raw HepMC and REC MCParticles."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import zip_longest
import json
import math
from pathlib import Path
import statistics
import sys

import pyhepmc
from podio import root_io

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from modules.fcc_tau_spin import (  # noqa: E402
    FourMomentum,
    RunningMoments,
    boost_four_vector,
    find_beams,
    find_tau_pair,
    inspect_terminal_decay,
    read_kkmc_hepmc_tau_metadata,
    records_from_event,
    records_from_hepmc_event,
    tau_minus_longitudinal_axis_in_rest,
    tau_minus_pi_nu_observables,
)


BIN_EDGES = (-1.0, -0.5, 0.0, 0.5, 1.0)
EQUIVALENCE_THRESHOLD = 2.0e-4


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Compare KKMC raw-HepMC and REC-MCParticles tau-spin observables.",
    )
    result.add_argument("--raw", required=True, type=Path)
    result.add_argument("--rec", required=True, type=Path)
    result.add_argument("--events", required=True, type=int)
    result.add_argument("--output-json", required=True, type=Path)
    return result


def delta_summary(values: list[float]) -> dict[str, float | int]:
    absolute = [abs(value) for value in values]
    return {
        "N": len(values),
        "max_abs": max(absolute),
        "median_abs": statistics.median(absolute),
        "rms": math.sqrt(statistics.fmean(value * value for value in values)),
    }


def bin_index(value: float) -> int:
    for index, (low, high) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
        if low <= value < high or (index == len(BIN_EDGES) - 2 and value == high):
            return index
    raise ValueError(f"cos(theta_tau) outside frozen bins: {value}")


def polarization_summary(values: list[float]) -> dict[str, float | int]:
    moments = RunningMoments()
    for value in values:
        moments.add(value)
    if not moments.count:
        raise ValueError("empty polarization population")
    error = (
        3.0 * moments.sample_std / math.sqrt(moments.count)
        if moments.count >= 2 else float("nan")
    )
    return {
        "N": moments.count,
        "mean_hL": moments.mean,
        "P_L": 3.0 * moments.mean,
        "stat_error_P_L": error,
    }


def metadata_h_l(raw_particle, tau_minus, tau_plus) -> float:
    metadata = read_kkmc_hepmc_tau_metadata(raw_particle)
    stored_lab = FourMomentum(*metadata.polarimetric_in_lab_frame)
    stored_rest = boost_four_vector(stored_lab, tau_minus, to_rest=True)
    magnitude = math.sqrt(
        stored_rest.px**2 + stored_rest.py**2 + stored_rest.pz**2
    )
    if magnitude == 0.0:
        raise ValueError("stored KKMC polarimetric spatial direction is zero")
    direction = (
        stored_rest.px / magnitude,
        stored_rest.py / magnitude,
        stored_rest.pz / magnitude,
    )
    axis = tau_minus_longitudinal_axis_in_rest(tau_minus, tau_plus)
    return sum(left * right for left, right in zip(direction, axis))


def pair_and_decay(records):
    minus, plus = find_tau_pair(records)
    decay = inspect_terminal_decay(records, minus)
    return minus, plus, decay


def mapping_description(records) -> dict:
    electron, positron = find_beams(records)
    minus, plus, minus_decay = pair_and_decay(records)
    plus_decay = inspect_terminal_decay(records, plus)
    tau_minus = records[minus.terminal_index].momentum
    tau_plus = records[plus.terminal_index].momentum
    pair_energy = tau_minus.energy + tau_plus.energy
    pair_px = tau_minus.px + tau_plus.px
    pair_py = tau_minus.py + tau_plus.py
    pair_pz = tau_minus.pz + tau_plus.pz
    mass = math.sqrt(max(0.0, pair_energy**2 - pair_px**2 - pair_py**2 - pair_pz**2))
    return {
        "beam_pdgs": [electron.pdg, positron.pdg],
        "tau_minus_pdg": records[minus.terminal_index].pdg,
        "tau_plus_pdg": records[plus.terminal_index].pdg,
        "tau_minus_copy_count": len(minus.copies),
        "tau_plus_copy_count": len(plus.copies),
        "tau_minus_daughter_pdgs": sorted(minus_decay.daughter_pdgs),
        "tau_plus_daughter_pdgs": sorted(plus_decay.daughter_pdgs),
        "tau_minus_decay": minus_decay.classification,
        "tau_plus_decay": plus_decay.classification,
        "tau_pair_mass": mass,
    }


def main() -> int:
    args = parser().parse_args()
    if args.events != 2000:
        raise ValueError("this validation is fixed to exactly 2000 KKMC events")
    for path in (args.raw, args.rec):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    counts = {
        "events": 0,
        "raw_valid_tau_pairs": 0,
        "rec_valid_tau_pairs": 0,
        "raw_pi_nu_clean": 0,
        "rec_pi_nu_clean": 0,
        "selected_by_both": 0,
    }
    raw_only: list[int] = []
    rec_only: list[int] = []
    invalid_raw: list[dict] = []
    invalid_rec: list[dict] = []
    first_five: list[dict] = []
    cos_deltas: list[float] = []
    delta_meta_raw: list[float] = []
    delta_rec_raw: list[float] = []
    delta_rec_meta: list[float] = []
    largest_rows: list[dict] = []
    migrations: list[int] = []
    per_route = {
        "meta": [[] for _ in range(4)],
        "hepmc": [[] for _ in range(4)],
        "rec": [[] for _ in range(4)],
    }
    inclusive = {route: [] for route in per_route}
    sentinel = object()

    rec_events = root_io.Reader(str(args.rec)).get("events")
    with pyhepmc.open(str(args.raw)) as raw_events:
        for event_index, (raw_event, rec_event) in enumerate(
            zip_longest(raw_events, rec_events, fillvalue=sentinel),
        ):
            if event_index >= args.events:
                raise IndexError("raw or REC contains more than the required 2000 events")
            if raw_event is sentinel or rec_event is sentinel:
                raise IndexError(f"raw/REC event-count mismatch at entry {event_index}")
            counts["events"] += 1
            raw_objects = tuple(raw_event.particles)
            raw_records = records_from_hepmc_event(raw_event)
            rec_records = records_from_event(rec_event)

            if event_index < 5:
                raw_description = mapping_description(raw_records)
                rec_description = mapping_description(rec_records)
                structural_keys = tuple(key for key in raw_description if key != "tau_pair_mass")
                first_five.append({
                    "entry": event_index,
                    "raw_event_number": int(raw_event.event_number),
                    "structure_equal": all(
                        raw_description[key] == rec_description[key]
                        for key in structural_keys
                    ),
                    "raw": raw_description,
                    "rec": rec_description,
                    "tau_pair_mass_delta": (
                        rec_description["tau_pair_mass"] - raw_description["tau_pair_mass"]
                    ),
                })

            try:
                raw_minus, raw_plus, raw_decay = pair_and_decay(raw_records)
                counts["raw_valid_tau_pairs"] += 1
            except Exception as exc:
                invalid_raw.append({"event": event_index, "error": f"{type(exc).__name__}: {exc}"})
                raw_minus = raw_plus = raw_decay = None
            try:
                rec_minus, rec_plus, rec_decay = pair_and_decay(rec_records)
                counts["rec_valid_tau_pairs"] += 1
            except Exception as exc:
                invalid_rec.append({"event": event_index, "error": f"{type(exc).__name__}: {exc}"})
                rec_minus = rec_plus = rec_decay = None

            raw_clean = raw_decay is not None and raw_decay.classification == "pi_nu_clean"
            rec_clean = rec_decay is not None and rec_decay.classification == "pi_nu_clean"
            counts["raw_pi_nu_clean"] += int(raw_clean)
            counts["rec_pi_nu_clean"] += int(rec_clean)
            if raw_clean and not rec_clean:
                raw_only.append(event_index)
            if rec_clean and not raw_clean:
                rec_only.append(event_index)

            if raw_minus is not None and rec_minus is not None:
                raw_beam, _ = find_beams(raw_records)
                rec_beam, _ = find_beams(rec_records)
                raw_observable_for_angle = tau_minus_pi_nu_observables(
                    raw_beam.momentum,
                    raw_records[raw_minus.terminal_index].momentum,
                    raw_records[raw_plus.terminal_index].momentum,
                    raw_records[raw_decay.pion_index].momentum
                    if raw_clean else raw_records[raw_minus.terminal_index].momentum,
                ) if raw_clean else None
                rec_observable_for_angle = tau_minus_pi_nu_observables(
                    rec_beam.momentum,
                    rec_records[rec_minus.terminal_index].momentum,
                    rec_records[rec_plus.terminal_index].momentum,
                    rec_records[rec_decay.pion_index].momentum
                    if rec_clean else rec_records[rec_minus.terminal_index].momentum,
                ) if rec_clean else None
                if raw_observable_for_angle is None:
                    from modules.fcc_tau_spin import cos_theta_tau_minus
                    raw_cos = cos_theta_tau_minus(
                        raw_beam.momentum,
                        raw_records[raw_minus.terminal_index].momentum,
                        raw_records[raw_plus.terminal_index].momentum,
                    )
                else:
                    raw_cos = raw_observable_for_angle.cos_theta_tau
                if rec_observable_for_angle is None:
                    from modules.fcc_tau_spin import cos_theta_tau_minus
                    rec_cos = cos_theta_tau_minus(
                        rec_beam.momentum,
                        rec_records[rec_minus.terminal_index].momentum,
                        rec_records[rec_plus.terminal_index].momentum,
                    )
                else:
                    rec_cos = rec_observable_for_angle.cos_theta_tau
                cos_deltas.append(rec_cos - raw_cos)

            if not (raw_clean and rec_clean):
                continue
            counts["selected_by_both"] += 1
            raw_observable = raw_observable_for_angle
            rec_observable = rec_observable_for_angle
            raw_tau_minus = raw_records[raw_minus.terminal_index]
            raw_tau_plus = raw_records[raw_plus.terminal_index]
            h_meta = metadata_h_l(
                raw_objects[raw_minus.terminal_index],
                raw_tau_minus.momentum,
                raw_tau_plus.momentum,
            )
            h_raw = raw_observable.h_l
            h_rec = rec_observable.h_l
            delta_meta_raw.append(h_meta - h_raw)
            delta_rec_raw.append(h_rec - h_raw)
            delta_rec_meta.append(h_rec - h_meta)
            raw_bin = bin_index(raw_observable.cos_theta_tau)
            rec_bin = bin_index(rec_observable.cos_theta_tau)
            if raw_bin != rec_bin:
                migrations.append(event_index)
            per_route["meta"][raw_bin].append(h_meta)
            per_route["hepmc"][raw_bin].append(h_raw)
            per_route["rec"][rec_bin].append(h_rec)
            inclusive["meta"].append(h_meta)
            inclusive["hepmc"].append(h_raw)
            inclusive["rec"].append(h_rec)
            largest_rows.append({
                "event": event_index,
                "h_L_meta": h_meta,
                "h_L_hepmc": h_raw,
                "h_L_REC": h_rec,
                "cos_theta_raw": raw_observable.cos_theta_tau,
                "cos_theta_REC": rec_observable.cos_theta_tau,
                "abs_delta_REC_raw": abs(h_rec - h_raw),
            })

    if counts["events"] != args.events:
        raise IndexError(f"expected {args.events} events, processed {counts['events']}")

    selection_matches = not raw_only and not rec_only and not invalid_raw and not invalid_rec
    cos_summary = delta_summary(cos_deltas)
    h_l_summaries = {
        "metadata_minus_hepmc": delta_summary(delta_meta_raw),
        "REC_minus_hepmc": delta_summary(delta_rec_raw),
        "REC_minus_metadata": delta_summary(delta_rec_meta),
    }
    threshold_pass = (
        cos_summary["max_abs"] < EQUIVALENCE_THRESHOLD
        and h_l_summaries["REC_minus_hepmc"]["max_abs"] < EQUIVALENCE_THRESHOLD
    )
    mapping_pass = all(row["structure_equal"] for row in first_five)
    bins = []
    for index, (low, high) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
        route_summaries = {
            route: polarization_summary(per_route[route][index])
            for route in per_route
        }
        bins.append({"low": low, "high": high, **route_summaries})
    inclusive_summary = {
        route: polarization_summary(values) for route, values in inclusive.items()
    }
    metadata_crosscheck_pass = (
        h_l_summaries["metadata_minus_hepmc"]["max_abs"] < 1.0e-4
    )
    status = (
        "KKMC_REC_PARTON_INTERFACE_VALIDATED"
        if mapping_pass and selection_matches and threshold_pass
        and metadata_crosscheck_pass and not migrations
        else "KKMC_RAW_REC_OBSERVABLE_MISMATCH"
    )
    payload = {
        "status": status,
        "provenance": {
            "raw": str(args.raw),
            "rec": str(args.rec),
            "events_required": args.events,
            "rec_interface": "MCParticles only",
        },
        "thresholds": {
            "raw_REC_cos_theta": EQUIVALENCE_THRESHOLD,
            "raw_REC_h_L": EQUIVALENCE_THRESHOLD,
            "metadata_raw_h_L": 1.0e-4,
        },
        "event_mapping": {
            "rule": "raw entry i maps to REC entry i",
            "first_five": first_five,
            "pass": mapping_pass,
        },
        "selection": {
            **counts,
            "raw_other": counts["raw_valid_tau_pairs"] - counts["raw_pi_nu_clean"],
            "rec_other": counts["rec_valid_tau_pairs"] - counts["rec_pi_nu_clean"],
            "raw_only_event_ids": raw_only,
            "rec_only_event_ids": rec_only,
            "invalid_raw": invalid_raw,
            "invalid_rec": invalid_rec,
            "pass": selection_matches,
        },
        "cos_theta_REC_minus_raw": cos_summary,
        "h_L_differences": h_l_summaries,
        "largest_abs_h_L_REC_minus_raw": sorted(
            largest_rows, key=lambda row: row["abs_delta_REC_raw"], reverse=True,
        )[:5],
        "bin_migration": {"N": len(migrations), "event_ids": migrations},
        "polarization_bins": bins,
        "polarization_inclusive": inclusive_summary,
        "frozen_estimator_unchanged": True,
        "rec_detector_objects_used": [],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status == "KKMC_REC_PARTON_INTERFACE_VALIDATED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
