#!/usr/bin/env python3
"""Tiny diagnostic CLI for the generator-level tau-spin event layer."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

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
    pi_nu_polarimeter_validation,
    polarimetric_pi_nu,
    read_kkmc_hepmc_tau_metadata,
    read_kkmc_tau_metadata,
    records_from_event,
    records_from_hepmc_event,
    records_from_stdhep_event,
    tau_minus_longitudinal_axis_in_rest,
    tau_minus_pi_nu_observables,
)


PI_POLARIMETER_ATOL = 5.0e-4
REST_FRAME_LIMITS = {
    "direction_angle": 1.0e-4,
    "delta_ht": 1.0e-4,
    "delta_norm": 1.0e-4,
    "null_residual": 2.0e-4,
}


def _components(vector):
    return (vector.px, vector.py, vector.pz, vector.energy)


def _spatial_angle(left, right) -> float:
    left_norm = math.sqrt(sum(value * value for value in left[:3]))
    right_norm = math.sqrt(sum(value * value for value in right[:3]))
    cosine = sum(a * b for a, b in zip(left[:3], right[:3])) / (left_norm * right_norm)
    return math.acos(max(-1.0, min(1.0, cosine)))


def _minkowski_square(vector) -> float:
    return vector[3] * vector[3] - sum(value * value for value in vector[:3])


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Inspect terminal generator taus.")
    result.add_argument("--sample", required=True, choices=("kkmc", "pythia8", "whizard"))
    result.add_argument("--input", required=True, type=Path)
    result.add_argument("--format", required=True, choices=("hepmc", "stdhep", "edm4hep"))
    result.add_argument("--max-events", type=int, default=5)
    result.add_argument("--dump-terminal-taus", action="store_true")
    result.add_argument("--dump-pi-decays", action="store_true")
    result.add_argument("--dump-kkmc-metadata", action="store_true")
    result.add_argument("--validate-pi-polarimeter", action="store_true")
    result.add_argument("--measure-pl-minus", action="store_true")
    result.add_argument("--crosscheck-hl-metadata", action="store_true")
    result.add_argument("--stdhep-files", type=int, default=1)
    result.add_argument("--events-per-file", type=int, default=100000)
    result.add_argument("--summary-json", type=Path)
    return result


def _hepmc_input_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file() and path.stat().st_size:
        return (path,)
    if path.is_dir():
        paths = sorted(
            path.glob("out_*.hepmc"),
            key=lambda item: int(item.stem.rsplit("_", 1)[1]),
        )
        if paths and all(item.stat().st_size for item in paths):
            return tuple(paths)
    raise FileNotFoundError(path)


def _stdhep_input_paths(path: Path, number_of_files: int) -> tuple[Path, ...]:
    if number_of_files < 1:
        raise ValueError("--stdhep-files must be positive")
    if path.is_file() and path.stat().st_size:
        if number_of_files != 1:
            raise ValueError("one StdHep input file cannot satisfy --stdhep-files > 1")
        return (path,)
    if path.is_dir():
        paths = tuple(sorted(path.glob("events_*.stdhep.gz")))
        if len(paths) < number_of_files:
            raise ValueError(
                f"requested {number_of_files} StdHep files, found {len(paths)}"
            )
        selected = paths[:number_of_files]
        if not all(item.stat().st_size for item in selected):
            raise ValueError("selected StdHep input contains an empty file")
        return selected
    raise FileNotFoundError(path)


def _stdhep_events(read_path: Path, source_name: str, limit: int):
    from pyLCIO.io.StdHepReader import StdHepReader

    reader = StdHepReader(str(read_path))
    try:
        header_events = int(reader.getNumberOfEvents())
        if header_events < limit:
            raise IndexError(
                f"{source_name} header has {header_events} events; {limit} required"
            )
        print(
            f"stdhep_input file={source_name} header_events={header_events} "
            f"processing={limit}"
        )
        for event_in_file in range(limit):
            try:
                event = next(reader)
            except StopIteration as exc:
                raise IndexError(
                    f"{source_name} ended after {event_in_file} events; {limit} required"
                ) from exc
            yield (
                source_name,
                event_in_file,
                int(event.getEventNumber()),
                None,
                records_from_stdhep_event(event),
            )
    finally:
        reader.__close__()


def _common_generator_events(args):
    """Yield format-neutral records while keeping raw readers outside physics."""
    if args.format == "hepmc":
        import pyhepmc

        emitted = 0
        for input_path in _hepmc_input_paths(args.input):
            with pyhepmc.open(str(input_path)) as events:
                for event_in_file, event in enumerate(events):
                    if emitted >= args.max_events:
                        return
                    yield (
                        input_path.name,
                        event_in_file,
                        int(event.event_number),
                        tuple(event.particles),
                        records_from_hepmc_event(event),
                    )
                    emitted += 1
        return

    if args.format == "stdhep":
        paths = _stdhep_input_paths(args.input, args.stdhep_files)
        emitted = 0
        for input_path in paths:
            remaining = args.max_events - emitted
            if remaining <= 0:
                return
            limit = min(args.events_per_file, remaining)
            if input_path.suffix == ".gz":
                with tempfile.TemporaryDirectory(
                    prefix="fcc_tau_spin_stdhep_", dir="/tmp",
                ) as temporary_directory:
                    read_path = Path(temporary_directory) / input_path.stem
                    with gzip.open(input_path, "rb") as source, read_path.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    yield from _stdhep_events(read_path, input_path.name, limit)
            else:
                yield from _stdhep_events(input_path, input_path.name, limit)
            emitted += limit
        if emitted != args.max_events:
            raise IndexError(
                f"selected StdHep inputs provide {emitted} requested events, "
                f"not {args.max_events}"
            )
        return

    raise ValueError(f"no raw-generator adapter for format {args.format}")


def _pl_summary(moments: RunningMoments) -> tuple[float, float, float]:
    mean = moments.mean
    polarization = 3.0 * moments.mean
    statistical_error = (
        3.0 * moments.sample_std / math.sqrt(moments.count)
        if moments.count >= 2 else float("nan")
    )
    return mean, polarization, statistical_error


def _measure_pl_minus(args) -> int:
    """Measure raw-generator tau- pi-nu longitudinal polarization from daughters."""
    bin_edges = (-1.0, -0.5, 0.0, 0.5, 1.0)
    bin_moments = [RunningMoments() for _ in range(len(bin_edges) - 1)]
    inclusive_moments = RunningMoments()
    cos_moments = RunningMoments()
    cos_minimum = float("inf")
    cos_maximum = float("-inf")
    h_l_minimum = float("inf")
    h_l_maximum = float("-inf")
    diagnostics_printed = 0
    total_events = 0
    valid_tau_pairs = 0
    invalid_tau_pairs = 0
    clean_tau_minus = 0
    other_with_direct_terminal_photon = 0
    out_of_range_cos = 0
    out_of_range_h_l = 0

    for source_name, event_in_file, event_number, raw_particles, particles in (
        _common_generator_events(args)
    ):
        event_index = total_events
        total_events += 1
        try:
            beam_minus, _ = find_beams(particles)
            tau_minus_branch, tau_plus_branch = find_tau_pair(particles)
        except (IndexError, ValueError):
            invalid_tau_pairs += 1
            continue
        valid_tau_pairs += 1
        decay = inspect_terminal_decay(particles, tau_minus_branch)
        if decay.classification != "pi_nu_clean":
            other_with_direct_terminal_photon += int(bool(decay.photon_indices))
            continue
        clean_tau_minus += 1
        tau_minus = particles[tau_minus_branch.terminal_index]
        tau_plus = particles[tau_plus_branch.terminal_index]
        pion_minus = particles[decay.pion_index]
        observable = tau_minus_pi_nu_observables(
            beam_minus.momentum,
            tau_minus.momentum,
            tau_plus.momentum,
            pion_minus.momentum,
        )
        cos_theta = observable.cos_theta_tau
        h_l = observable.h_l
        out_of_range_cos += int(cos_theta < -1.0 or cos_theta > 1.0)
        out_of_range_h_l += int(h_l < -1.0 or h_l > 1.0)
        inclusive_moments.add(h_l)
        cos_moments.add(cos_theta)
        cos_minimum = min(cos_minimum, cos_theta)
        cos_maximum = max(cos_maximum, cos_theta)
        h_l_minimum = min(h_l_minimum, h_l)
        h_l_maximum = max(h_l_maximum, h_l)

        if diagnostics_printed < 5:
            tau_minus_identity = (
                raw_particles[tau_minus.index].id
                if raw_particles is not None else tau_minus.index
            )
            tau_plus_identity = (
                raw_particles[tau_plus.index].id
                if raw_particles is not None else tau_plus.index
            )
            print(
                f"diagnostic event={event_index} file={source_name} "
                f"event_in_file={event_in_file} source_event={event_number} "
                f"tau_minus_record={tau_minus_identity} "
                f"tau_plus_record={tau_plus_identity} "
                f"terminal_daughter_pdgs={list(decay.daughter_pdgs)} "
                f"cos_theta_tau={cos_theta:.12g} h_L={h_l:.12g} "
                f"tau_pair_mass={observable.tau_pair_mass:.12g} "
                f"tau_minus_energy_pair_frame="
                f"{observable.tau_minus_energy_pair_frame:.12g}"
            )
            diagnostics_printed += 1

        for bin_index, (low, high) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            if low <= cos_theta < high or (bin_index == 3 and cos_theta == high):
                bin_moments[bin_index].add(h_l)
                break
        else:
            raise ValueError(f"cos(theta_tau) did not enter a physical bin: {cos_theta}")

    if total_events != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {total_events}")
    if not inclusive_moments.count:
        raise ValueError("no clean tau- -> pi- nu_tau events found")

    print(
        f"event_statistics total={total_events} valid_tau_pairs={valid_tau_pairs} "
        f"invalid_tau_pairs={invalid_tau_pairs} tau_minus_pi_nu_clean={clean_tau_minus} "
        f"tau_minus_other={valid_tau_pairs - clean_tau_minus} "
        f"other_with_direct_terminal_photon={other_with_direct_terminal_photon} "
        f"rejected_or_other={total_events - clean_tau_minus}"
    )
    print("cos_theta_low,cos_theta_high,N,mean_hL,P_L,stat_error_P_L")
    bin_payloads = []
    for low, high, moments in zip(bin_edges[:-1], bin_edges[1:], bin_moments):
        if moments.count:
            mean, polarization, error = _pl_summary(moments)
        else:
            mean = polarization = error = float("nan")
        print(
            f"{low:.1f},{high:.1f},{moments.count},{mean:.12g},"
            f"{polarization:.12g},{error:.12g}"
        )
        bin_payloads.append({
            "low": low,
            "high": high,
            "N": moments.count,
            "mean_hL": mean,
            "P_L": polarization,
            "stat_error_P_L": error,
        })
    inclusive_mean, inclusive_polarization, inclusive_error = _pl_summary(
        inclusive_moments,
    )
    print(
        f"inclusive N={inclusive_moments.count} mean_hL={inclusive_mean:.12g} "
        f"P_L={inclusive_polarization:.12g} stat_error_P_L={inclusive_error:.12g}"
    )
    print(
        f"sanity mean_cos_theta_tau={cos_moments.mean:.12g} "
        f"range_cos_theta_tau=[{cos_minimum:.12g},{cos_maximum:.12g}] "
        f"mean_hL={inclusive_moments.mean:.12g} "
        f"range_hL=[{h_l_minimum:.12g},{h_l_maximum:.12g}] "
        f"out_of_range_cos={out_of_range_cos} out_of_range_hL={out_of_range_h_l} "
        f"bin_counts={[moments.count for moments in bin_moments]}"
    )
    print("estimator_inputs=raw_generator_beams_terminal_taus_and_pi_minus_only")
    if args.summary_json:
        payload = {
            "sample": args.sample,
            "format": args.format,
            "input": str(args.input),
            "events_processed": total_events,
            "valid_tau_pairs": valid_tau_pairs,
            "invalid_tau_pairs": invalid_tau_pairs,
            "tau_minus_pi_nu_clean": clean_tau_minus,
            "tau_minus_other": valid_tau_pairs - clean_tau_minus,
            "other_with_direct_terminal_photon": other_with_direct_terminal_photon,
            "bins": bin_payloads,
            "inclusive": {
                "N": inclusive_moments.count,
                "mean_hL": inclusive_mean,
                "P_L": inclusive_polarization,
                "stat_error_P_L": inclusive_error,
            },
            "sanity": {
                "mean_cos_theta_tau": cos_moments.mean,
                "range_cos_theta_tau": [cos_minimum, cos_maximum],
                "mean_hL": inclusive_moments.mean,
                "range_hL": [h_l_minimum, h_l_maximum],
                "out_of_range_cos": out_of_range_cos,
                "out_of_range_hL": out_of_range_h_l,
            },
        }
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"summary_json={args.summary_json}")
    return 0


def _crosscheck_hl_metadata(args) -> int:
    """Compare daughters-only h_L with projected KKMC validation metadata."""
    import pyhepmc

    deltas = []
    processed = 0
    with pyhepmc.open(str(args.input)) as events:
        for event_index, event in enumerate(events):
            if event_index >= args.max_events:
                break
            processed += 1
            raw_particles = tuple(event.particles)
            particles = records_from_hepmc_event(event)
            beam_minus, _ = find_beams(particles)
            tau_minus_branch, tau_plus_branch = find_tau_pair(particles)
            decay = inspect_terminal_decay(particles, tau_minus_branch)
            if decay.classification != "pi_nu_clean":
                continue
            tau_minus = particles[tau_minus_branch.terminal_index]
            tau_plus = particles[tau_plus_branch.terminal_index]
            pion_minus = particles[decay.pion_index]
            daughters = tau_minus_pi_nu_observables(
                beam_minus.momentum,
                tau_minus.momentum,
                tau_plus.momentum,
                pion_minus.momentum,
            )
            metadata = read_kkmc_hepmc_tau_metadata(
                raw_particles[tau_minus_branch.terminal_index],
            )
            stored_lab = FourMomentum(*metadata.polarimetric_in_lab_frame)
            stored_rest = boost_four_vector(stored_lab, tau_minus.momentum, to_rest=True)
            stored_norm = math.sqrt(
                stored_rest.px**2 + stored_rest.py**2 + stored_rest.pz**2
            )
            if stored_norm == 0.0:
                raise ValueError("stored KKMC polarimetric spatial direction is zero")
            stored_direction = (
                stored_rest.px / stored_norm,
                stored_rest.py / stored_norm,
                stored_rest.pz / stored_norm,
            )
            axis = tau_minus_longitudinal_axis_in_rest(
                tau_minus.momentum, tau_plus.momentum,
            )
            metadata_h_l = sum(a * b for a, b in zip(stored_direction, axis))
            deltas.append(daughters.h_l - metadata_h_l)

    if processed != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {processed}")
    absolute = [abs(value) for value in deltas]
    rms = math.sqrt(statistics.fmean(value * value for value in deltas))
    maximum = max(absolute)
    print(
        f"KKMC_hL_crosscheck N={len(deltas)} max_abs_delta_hL={maximum:.12g} "
        f"median_abs_delta_hL={statistics.median(absolute):.12g} "
        f"rms_delta_hL={rms:.12g} tolerance=1e-4"
    )
    passed = bool(deltas) and maximum < 1.0e-4
    print("KKMC_HL_CROSSCHECK_PASS" if passed else "KKMC_HL_CROSSCHECK_FAIL")
    return 0 if passed else 2



def _validate_hepmc(args) -> int:
    import pyhepmc

    rows = {"tau-": [], "tau+": []}
    decay_counts = {
        label: {"terminal": 0, "pi_nu_clean": 0, "other": 0, "other_with_photon": 0}
        for label in rows
    }
    processed = 0
    with pyhepmc.open(str(args.input)) as events:
        for event_index, event in enumerate(events):
            if event_index >= args.max_events:
                break
            raw_particles = tuple(event.particles)
            particles = records_from_hepmc_event(event)
            beam_minus, beam_plus = find_beams(particles)
            tau_minus, tau_plus = find_tau_pair(particles)
            if args.dump_terminal_taus or args.dump_pi_decays or args.dump_kkmc_metadata:
                print(
                    f"event={event_index} hepmc_event={event.event_number} "
                    f"beams=e-#{raw_particles[beam_minus.index].id},"
                    f"e+#{raw_particles[beam_plus.index].id}"
                )
            for label, branch in (("tau-", tau_minus), ("tau+", tau_plus)):
                terminal = particles[branch.terminal_index]
                raw_terminal = raw_particles[branch.terminal_index]
                decay = inspect_terminal_decay(particles, branch)
                counts = decay_counts[label]
                counts["terminal"] += 1
                counts[decay.classification] += 1
                if decay.classification != "pi_nu_clean" and decay.photon_indices:
                    counts["other_with_photon"] += 1
                if args.dump_terminal_taus:
                    print(
                        f"  {label} copies={list(branch.copies)} terminal={terminal.index} "
                        f"hepmc_id={raw_terminal.id} pdg={terminal.pdg} "
                        f"daughters={list(decay.daughter_pdgs)}"
                    )
                if args.dump_pi_decays:
                    print(
                        f"  {label} decay={decay.classification} "
                        f"photon_indices={list(decay.photon_indices)}"
                    )
                if args.dump_kkmc_metadata:
                    metadata = read_kkmc_hepmc_tau_metadata(raw_terminal)
                    print(
                        f"  {label} hepmc_id={metadata.hepmc_particle_id} "
                        f"approximateHelicity={metadata.approximate_helicity:g} "
                        f"polarimetricInLabFrame={list(metadata.polarimetric_in_lab_frame)}"
                    )
                if args.validate_pi_polarimeter and decay.classification == "pi_nu_clean":
                    pion = particles[decay.pion_index]
                    metadata = read_kkmc_hepmc_tau_metadata(raw_terminal)
                    stored = FourMomentum(
                        metadata.polarimetric_in_lab_frame[0],
                        metadata.polarimetric_in_lab_frame[1],
                        metadata.polarimetric_in_lab_frame[2],
                        metadata.polarimetric_in_lab_frame[3],
                    )
                    diagnostics = pi_nu_polarimeter_validation(
                        terminal.momentum, pion.momentum, terminal.pdg, stored,
                    )
                    rows[label].append({
                        "event": event_index,
                        "hepmc_id": metadata.hepmc_particle_id,
                        "diagnostics": diagnostics,
                    })
            processed += 1

    if processed != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {processed}")
    print(f"events_processed={processed}")
    for label in ("tau-", "tau+"):
        counts = decay_counts[label]
        print(
            f"decays {label}: terminal={counts['terminal']} "
            f"pi_nu_clean={counts['pi_nu_clean']} other={counts['other']} "
            f"other_with_photon={counts['other_with_photon']}"
        )
    if not args.validate_pi_polarimeter:
        return 0

    metrics = tuple(REST_FRAME_LIMITS)
    any_failures = 0
    all_rows = []
    for label in ("tau-", "tau+"):
        charge_rows = rows[label]
        all_rows.extend((label, row) for row in charge_rows)
        charge_failed = set()
        print(f"validation {label}: N={len(charge_rows)}")
        for metric in metrics:
            values = [getattr(row["diagnostics"], metric) for row in charge_rows]
            failures = [
                index for index, value in enumerate(values)
                if value >= REST_FRAME_LIMITS[metric]
            ]
            charge_failed.update(failures)
            print(
                f"  {metric}: max={max(values) if values else float('nan'):.12g} "
                f"median={statistics.median(values) if values else float('nan'):.12g} "
                f"limit={REST_FRAME_LIMITS[metric]:.1e} failures={len(failures)}"
            )
        any_failures += len(charge_failed)
        print(f"  failures_any={len(charge_failed)}")
        if len(charge_rows) > 1:
            gammas = [row["diagnostics"].tau_gamma for row in charge_rows]
            gmean = statistics.fmean(gammas)
            for metric in metrics:
                values = [getattr(row["diagnostics"], metric) for row in charge_rows]
                vmean = statistics.fmean(values)
                numerator = sum((g-gmean)*(v-vmean) for g, v in zip(gammas, values))
                denominator = math.sqrt(
                    sum((g-gmean)**2 for g in gammas)
                    * sum((v-vmean)**2 for v in values)
                )
                correlation = numerator / denominator if denominator else float("nan")
                print(f"  corr(gamma,{metric})={correlation:.6g}")

    for metric in metrics:
        label, row = max(
            all_rows, key=lambda item: getattr(item[1]["diagnostics"], metric),
        )
        d = row["diagnostics"]
        print(
            f"worst {metric}: event={row['event']} charge={label} "
            f"hepmc_id={row['hepmc_id']} gamma={d.tau_gamma:.12g}\n"
            f"  hstar_ours={list(_components(d.hstar_ours))}\n"
            f"  hstar_kkmc={list(_components(d.hstar_kkmc))}\n"
            f"  direction_angle={d.direction_angle:.12g} delta_ht={d.delta_ht:.12g} "
            f"delta_norm={d.delta_norm:.12g} null_residual={d.null_residual:.12g}"
        )

    passed = bool(rows["tau-"]) and bool(rows["tau+"]) and any_failures == 0
    print("VALIDATION_CONTRACT_PASS" if passed else "VALIDATION_CONTRACT_NEEDS_REVISION")
    return 0 if passed else 2

def main() -> int:
    args = parser().parse_args()
    modes = (
        args.validate_pi_polarimeter,
        args.measure_pl_minus,
        args.crosscheck_hl_metadata,
    )
    if sum(bool(mode) for mode in modes) > 1:
        raise ValueError("validation, cross-check, and P_L modes are mutually exclusive")
    if args.measure_pl_minus:
        maximum = 1000000 if args.sample == "whizard" else (
            10000 if args.sample == "pythia8" else 2000
        )
    else:
        maximum = 2000 if args.crosscheck_hl_metadata else (
            200 if args.validate_pi_polarimeter else 5
        )
    if not 1 <= args.max_events <= maximum:
        raise ValueError(f"diagnostic --max-events must be between 1 and {maximum}")
    if args.measure_pl_minus and args.format == "hepmc":
        _hepmc_input_paths(args.input)
    elif args.measure_pl_minus and args.format == "stdhep":
        _stdhep_input_paths(args.input, args.stdhep_files)
    elif not args.input.is_file() or args.input.stat().st_size == 0:
        raise FileNotFoundError(args.input)
    if args.dump_kkmc_metadata and args.sample != "kkmc":
        raise ValueError("--dump-kkmc-metadata is valid only for --sample kkmc")
    if args.validate_pi_polarimeter and (args.sample != "kkmc" or args.format != "hepmc"):
        raise ValueError("--validate-pi-polarimeter requires --sample kkmc --format hepmc")
    valid_measure_input = (
        (args.sample in ("kkmc", "pythia8") and args.format == "hepmc")
        or (args.sample == "whizard" and args.format == "stdhep")
    )
    if args.measure_pl_minus and not valid_measure_input:
        raise ValueError("--measure-pl-minus requires raw KKMC/PYTHIA8 HepMC or WHIZARD StdHep")
    if args.events_per_file < 1:
        raise ValueError("--events-per-file must be positive")
    if args.crosscheck_hl_metadata and (args.sample != "kkmc" or args.format != "hepmc"):
        raise ValueError("--crosscheck-hl-metadata requires raw KKMC HepMC")
    if not (args.dump_terminal_taus or args.dump_pi_decays or args.dump_kkmc_metadata
            or args.validate_pi_polarimeter or args.measure_pl_minus
            or args.crosscheck_hl_metadata):
        args.dump_terminal_taus = True
    if args.crosscheck_hl_metadata:
        return _crosscheck_hl_metadata(args)
    if args.measure_pl_minus:
        return _measure_pl_minus(args)
    if args.format == "hepmc":
        if args.validate_pi_polarimeter:
            print("validation frame: raw HepMC; no generator-to-SIM transformation")
        return _validate_hepmc(args)

    from podio import root_io

    processed = 0
    validation = {"tau-": [], "tau+": []}
    for event_index, frame in enumerate(root_io.Reader(str(args.input)).get("events")):
        if event_index >= args.max_events:
            break
        particles = records_from_event(frame)
        beam_minus, beam_plus = find_beams(particles)
        tau_minus, tau_plus = find_tau_pair(particles)
        print(f"event={event_index} beams=e-#{beam_minus.index},e+#{beam_plus.index}")
        for label, branch in (("tau-", tau_minus), ("tau+", tau_plus)):
            terminal = particles[branch.terminal_index]
            decay = inspect_terminal_decay(particles, branch)
            if args.dump_terminal_taus:
                print(
                    f"  {label} copies={list(branch.copies)} terminal={terminal.index} "
                    f"pdg={terminal.pdg} daughters={list(decay.daughter_pdgs)}"
                )
            if args.dump_pi_decays:
                print(
                    f"  {label} decay={decay.classification} "
                    f"photons={list(decay.photon_indices)}"
                )
            if args.dump_kkmc_metadata:
                metadata = read_kkmc_tau_metadata(frame, terminal)
                print(
                    f"  {label} hepmc_id={metadata.hepmc_particle_id} "
                    f"approximateHelicity={metadata.approximate_helicity:g} "
                    f"polarimetricInLabFrame={list(metadata.polarimetric_in_lab_frame)}"
                )
            if args.validate_pi_polarimeter and decay.classification == "pi_nu_clean":
                pion = particles[decay.pion_index]
                neutrino = particles[decay.neutrino_index]
                # Construct first, solely from kinematics. Read KKMC metadata only
                # afterwards as the external validation target.
                reconstructed = polarimetric_pi_nu(
                    terminal.momentum, pion.momentum, terminal.pdg,
                )
                metadata = read_kkmc_tau_metadata(frame, terminal)
                ours = _components(reconstructed)
                target = metadata.polarimetric_in_lab_frame
                residuals = tuple(a - b for a, b in zip(ours, target))
                max_abs = max(abs(value) for value in residuals)
                relative = max(
                    abs(value) / abs(reference)
                    for value, reference in zip(residuals, target)
                    if abs(reference) > 1.0e-12
                )
                angle = _spatial_angle(ours, target)
                validation[label].append(max_abs)
                print(
                    f"  {label} pi-polarimeter event={event_index} tau_index={terminal.index} "
                    f"hepmc_id={metadata.hepmc_particle_id}\n"
                    f"    tau_p4={list(_components(terminal.momentum))}\n"
                    f"    pion_p4={list(_components(pion.momentum))}\n"
                    f"    neutrino_p4={list(_components(neutrino.momentum))}\n"
                    f"    reconstructed={list(ours)}\n"
                    f"    kkmc={list(target)}\n"
                    f"    residual={list(residuals)} max_abs={max_abs:.9g} "
                    f"max_relative={relative:.9g} angle_rad={angle:.9g} "
                    f"invariant_ours={_minkowski_square(ours):.9g} "
                    f"invariant_kkmc={_minkowski_square(target):.9g}"
                )
        processed += 1
    if processed != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {processed}")
    if args.validate_pi_polarimeter:
        failed = False
        for label in ("tau-", "tau+"):
            values = validation[label]
            passed = bool(values) and max(values) <= PI_POLARIMETER_ATOL
            failed |= not passed
            print(
                f"summary {label}: N={len(values)} typical_max_abs="
                f"{statistics.median(values) if values else float('nan'):.9g} "
                f"maximum_abs={max(values) if values else float('nan'):.9g} "
                f"tolerance={PI_POLARIMETER_ATOL:.1e} "
                f"status={'PASS' if passed else 'FAIL'}"
            )
        return 2 if failed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
