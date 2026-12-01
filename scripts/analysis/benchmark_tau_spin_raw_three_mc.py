#!/usr/bin/env python3
"""Run and summarize the frozen raw-record pi/rho tau-spin benchmark."""
from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import asdict
import gzip
import hashlib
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
    boost_four_vector,
    cos_theta_tau_minus,
    find_beams,
    find_tau_pair,
    fit_longitudinal_polarization,
    inspect_terminal_decay,
    inspect_terminal_rho_decay,
    polarimetric_rho_nu,
    records_from_hepmc_event,
    records_from_stdhep_event,
    tau_minus_longitudinal_axis_in_rest,
    tau_minus_pi_nu_observables,
)

BIN_EDGES = (-1.0, -0.5, 0.0, 0.5, 1.0)
BIN_LABELS = ("[-1,-0.5)", "[-0.5,0)", "[0,0.5)", "[0.5,1]")
SAMPLES = ("KKMC", "P8", "W")
SAMPLE_LABELS = {
    "KKMC": "KKMCee+TAUOLA",
    "P8": "PYTHIA8 standalone",
    "W": "WHIZARD+PYTHIA6",
}
FROZEN_HASHES = {
    "polarimetric_pi_nu": "9fb60e18f5200465c34ce0d1f49c34e4efd5fd7183b3865a789810f3e9ea38e9",
    "polarimetric_rho_nu": "dd76fee5073eb6a706bb253e85f5a18aee48b414fff14fac457aff25c358e6a9",
    "fit_longitudinal_polarization": "74c8bbb283508a9c6203fec55bedb628c9f16afe6fc4a44b163133e7b1ac80c7",
    "cos_theta_tau_minus": "ca82871502390654218174d840eb75d7e758fe5e0025064ab876fb5966d0e918",
    "tau_minus_longitudinal_axis_in_rest": "33782f02b0f4b1e16dc709c27b86c20fe7cd43dfabfab3f6c094839dc931bb8d",
}


def source_hashes() -> dict[str, str]:
    source_path = REPO / "modules/fcc_tau_spin.py"
    source = source_path.read_text()
    tree = ast.parse(source)
    observed = {}
    for name in FROZEN_HASHES:
        node = next(
            item for item in tree.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name == name
        )
        observed[name] = hashlib.sha256(
            ast.get_source_segment(source, node).encode()
        ).hexdigest()
    if observed != FROZEN_HASHES:
        raise RuntimeError(f"frozen physics hashes changed: {observed}")
    return observed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    subparsers = result.add_subparsers(dest="command", required=True)
    sample = subparsers.add_parser("sample", help="analyze one raw generator sample")
    sample.add_argument("--sample", required=True, choices=SAMPLES)
    sample.add_argument("--input", required=True, type=Path)
    sample.add_argument("--format", required=True, choices=("hepmc", "stdhep"))
    sample.add_argument("--max-events", required=True, type=int)
    sample.add_argument("--stdhep-files", type=int, default=1)
    sample.add_argument("--events-per-file", type=int, default=100000)
    sample.add_argument("--output", required=True, type=Path)
    summary = subparsers.add_parser("summarize", help="build tables and plots")
    summary.add_argument("--kkmc", required=True, type=Path)
    summary.add_argument("--pythia8", required=True, type=Path)
    summary.add_argument("--whizard", required=True, type=Path)
    summary.add_argument("--output-dir", required=True, type=Path)
    one = subparsers.add_parser("summarize_one_sample", help="build tables and plots for one RAW sample")
    one.add_argument("--input", required=True, type=Path)
    one.add_argument("--label")
    one.add_argument("--output-dir", required=True, type=Path)
    return result


def hepmc_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file() and path.stat().st_size:
        return (path,)
    paths = tuple(path.glob("out_*.hepmc")) or tuple(
        path.glob("kk_ee_Ztautau_*.hepmc")
    )
    paths = sorted(paths, key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if not paths or not all(p.stat().st_size for p in paths):
        raise FileNotFoundError(path)
    return tuple(paths)


def stdhep_paths(path: Path, count: int) -> tuple[Path, ...]:
    if path.is_file() and path.stat().st_size:
        if count != 1:
            raise ValueError("a single StdHep input requires --stdhep-files 1")
        return (path,)
    paths = tuple(sorted(path.glob("events_*.stdhep.gz")))
    if count < 1 or len(paths) < count:
        raise ValueError(f"requested {count} StdHep files, found {len(paths)}")
    return paths[:count]


def raw_events(args, selected_paths: tuple[Path, ...]):
    emitted = 0
    if args.format == "hepmc":
        import pyhepmc

        for path in selected_paths:
            with pyhepmc.open(str(path)) as events:
                for event_in_file, event in enumerate(events):
                    if emitted >= args.max_events:
                        return
                    yield path.name, event_in_file, records_from_hepmc_event(event)
                    emitted += 1
        return

    from pyLCIO.io.StdHepReader import StdHepReader

    for path in selected_paths:
        if emitted >= args.max_events:
            break
        limit = min(args.events_per_file, args.max_events - emitted)
        with tempfile.TemporaryDirectory(prefix="fcc_tau_spin_stdhep_", dir="/tmp") as tmp:
            read_path = Path(tmp) / path.stem
            if path.suffix == ".gz":
                with gzip.open(path, "rb") as source, read_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
            else:
                read_path = path
            reader = StdHepReader(str(read_path))
            try:
                header_events = int(reader.getNumberOfEvents())
                if header_events < limit:
                    raise IndexError(f"{path} has {header_events} events; {limit} required")
                for event_in_file in range(limit):
                    event = next(reader)
                    yield path.name, event_in_file, records_from_stdhep_event(event)
                    emitted += 1
            finally:
                reader.__close__()
    if emitted != args.max_events:
        raise IndexError(f"requested {args.max_events} events, read {emitted}")


def bin_index(value: float) -> int:
    for index, (low, high) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
        if low <= value < high or (index == 3 and value == high):
            return index
    raise ValueError(f"cos(theta_tau) outside frozen bins: {value}")


def project_direction(vector: FourMomentum, axis: tuple[float, float, float]) -> float:
    norm = math.sqrt(vector.px**2 + vector.py**2 + vector.pz**2)
    if norm == 0.0:
        raise ValueError("zero polarimetric spatial norm")
    value = (vector.px * axis[0] + vector.py * axis[1] + vector.pz * axis[2]) / norm
    if abs(value) > 1.0 + 1.0e-12:
        raise ValueError(f"unphysical h_L={value}")
    return max(-1.0, min(1.0, value))


def is_pi_direct_photon_variant(particles, branch) -> bool:
    tau = particles[branch.terminal_index]
    pion, neutrino = ((-211, 16) if tau.pdg == 15 else (211, -16))
    pdgs = [particles[index].pdg for index in tau.children]
    return bool(pdgs.count(22)) and sorted(p for p in pdgs if p != 22) == sorted((pion, neutrino))


def fit_payload(values: list[float], *, pi_diagnostic: bool = False) -> dict:
    if not values:
        payload = {
            "p_hat": None,
            "log_likelihood_max": None,
            "interval_low": None,
            "interval_high": None,
            "lower_truncated": False,
            "upper_truncated": False,
            "n": 0,
            "err_low": None,
            "err_high": None,
            "mean_h_l": None,
            "h_l_min": None,
            "h_l_max": None,
        }
        if pi_diagnostic:
            payload["P_3mean"] = None
            payload["stat_error_3mean"] = None
        return payload
    fit = fit_longitudinal_polarization(values)
    payload = {
        **asdict(fit),
        "err_low": fit.p_hat - fit.interval_low,
        "err_high": fit.interval_high - fit.p_hat,
        "mean_h_l": statistics.fmean(values),
        "h_l_min": min(values),
        "h_l_max": max(values),
    }
    if pi_diagnostic:
        payload["P_3mean"] = 3.0 * payload["mean_h_l"]
        payload["stat_error_3mean"] = (
            3.0 * statistics.stdev(values) / math.sqrt(len(values))
            if len(values) > 1 else None
        )
    return payload


def channel_payload(bins: list[list[float]], *, pi_diagnostic: bool = False) -> dict:
    result = {
        label: fit_payload(values, pi_diagnostic=pi_diagnostic)
        for label, values in zip(BIN_LABELS, bins)
    }
    result["inclusive"] = fit_payload(
        [value for values in bins for value in values],
        pi_diagnostic=pi_diagnostic,
    )
    return result


def analyze_sample(args) -> int:
    hashes = source_hashes()
    selected_paths = (
        hepmc_paths(args.input)
        if args.format == "hepmc"
        else stdhep_paths(args.input, args.stdhep_files)
    )
    pi_bins = [[] for _ in BIN_LABELS]
    rho_bins = [[] for _ in BIN_LABELS]
    counts = {
        "events_processed": 0,
        "valid_tau_pairs": 0,
        "invalid_tau_pairs": 0,
        "pi_nu_clean": 0,
        "rho_nu_clean": 0,
        "pi_direct_terminal_photon": 0,
        "rho_direct_terminal_photon": 0,
        "other": 0,
    }
    for _source, _event_in_file, particles in raw_events(args, selected_paths):
        counts["events_processed"] += 1
        try:
            beam_minus, _ = find_beams(particles)
            tau_minus_branch, tau_plus_branch = find_tau_pair(particles)
        except (IndexError, ValueError):
            counts["invalid_tau_pairs"] += 1
            continue
        counts["valid_tau_pairs"] += 1
        tau_minus = particles[tau_minus_branch.terminal_index]
        tau_plus = particles[tau_plus_branch.terminal_index]
        cosine = cos_theta_tau_minus(
            beam_minus.momentum, tau_minus.momentum, tau_plus.momentum,
        )
        index = bin_index(cosine)
        pi_decay = inspect_terminal_decay(particles, tau_minus_branch)
        rho_decay = inspect_terminal_rho_decay(particles, tau_minus_branch)
        if pi_decay.classification == "pi_nu_clean":
            counts["pi_nu_clean"] += 1
            observables = tau_minus_pi_nu_observables(
                beam_minus.momentum,
                tau_minus.momentum,
                tau_plus.momentum,
                particles[pi_decay.pion_index].momentum,
            )
            if abs(observables.cos_theta_tau - cosine) > 1.0e-12:
                raise ValueError("pi observable uses a different production angle")
            pi_bins[index].append(observables.h_l)
        elif rho_decay.classification == "rho_nu_clean":
            counts["rho_nu_clean"] += 1
            h_lab = polarimetric_rho_nu(
                tau_minus.momentum,
                particles[rho_decay.charged_pion_index].momentum,
                particles[rho_decay.neutral_pion_index].momentum,
                particles[rho_decay.neutrino_index].momentum,
                tau_minus.pdg,
            )
            axis = tau_minus_longitudinal_axis_in_rest(
                tau_minus.momentum, tau_plus.momentum,
            )
            h_rest = boost_four_vector(h_lab, tau_minus.momentum, to_rest=True)
            rho_bins[index].append(project_direction(h_rest, axis))
        elif is_pi_direct_photon_variant(particles, tau_minus_branch):
            counts["pi_direct_terminal_photon"] += 1
        elif rho_decay.classification == "rho_nu_with_direct_photon":
            counts["rho_direct_terminal_photon"] += 1
        else:
            counts["other"] += 1
    if counts["events_processed"] != args.max_events:
        raise IndexError(
            f"requested {args.max_events} events, read {counts['events_processed']}"
        )
    if counts["valid_tau_pairs"] + counts["invalid_tau_pairs"] != args.max_events:
        raise RuntimeError("tau-pair census does not close")
    exclusive = sum(counts[key] for key in (
        "pi_nu_clean", "rho_nu_clean", "pi_direct_terminal_photon",
        "rho_direct_terminal_photon", "other",
    ))
    if exclusive != counts["valid_tau_pairs"]:
        raise RuntimeError("exclusive channel census does not close")
    combined_bins = [left + right for left, right in zip(pi_bins, rho_bins)]
    counts["pi_rho_usable_total"] = counts["pi_nu_clean"] + counts["rho_nu_clean"]
    payload = {
        "schema_version": "tau_spin_raw_three_mc_v1",
        "sample": args.sample,
        "sample_label": SAMPLE_LABELS[args.sample],
        "format": args.format,
        "raw_input_paths": [str(path) for path in selected_paths],
        "raw_input_sha256": {str(path): sha256(path) for path in selected_paths},
        "file_event_order": "numeric trailing-source-id order" if args.format == "hepmc" else "lexicographic events_*.stdhep.gz order",
        "events_per_file_limit": args.events_per_file if args.format == "stdhep" else None,
        "bin_edges": list(BIN_EDGES),
        "channel_counts": counts,
        "pi": channel_payload(pi_bins, pi_diagnostic=True),
        "rho": channel_payload(rho_bins),
        "combined": channel_payload(combined_bins),
        "physics_implementation_hashes": hashes,
        "estimator": "sum_i log(1 + P_L h_L_i), bounded to [-1,1]",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        f"{args.sample}: events={args.max_events} valid={counts['valid_tau_pairs']} "
        f"pi={counts['pi_nu_clean']} rho={counts['rho_nu_clean']} "
        f"combined={counts['pi_rho_usable_total']} output={args.output}"
    )
    return 0


def symmetric_sigma(fit: dict) -> float | None:
    if fit["err_low"] is None or fit["err_high"] is None:
        return None
    return 0.5 * (fit["err_low"] + fit["err_high"])


def difference(left: dict, right: dict) -> dict:
    if left["p_hat"] is None or right["p_hat"] is None:
        return {"delta": None, "approx_sigma": None, "approx_z": None}
    delta = left["p_hat"] - right["p_hat"]
    left_sigma, right_sigma = symmetric_sigma(left), symmetric_sigma(right)
    sigma = math.hypot(left_sigma, right_sigma) if left_sigma is not None and right_sigma is not None else None
    return {"delta": delta, "approx_sigma": sigma, "approx_z": delta / sigma if sigma else None}


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_available_fits(ax, positions, fits, *, color, label) -> None:
    points = [(x, fit) for x, fit in zip(positions, fits, strict=True)
              if all(fit[field] is not None for field in ("p_hat", "err_low", "err_high"))]
    ax.errorbar(
        [x for x, _ in points], [fit["p_hat"] for _, fit in points],
        yerr=[[fit["err_low"] for _, fit in points], [fit["err_high"] for _, fit in points]],
        marker="o", linestyle="none", capsize=3, color=color, label=label,
    )


def plot_channels(payloads: dict, channel: str, path: Path, subtitle: str, *, label: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"KKMC": "#0072B2", "P8": "#D55E00", "W": "#009E73"}
    offsets = {"KKMC": -0.04, "P8": 0.0, "W": 0.04}
    centers = [-0.75, -0.25, 0.25, 0.75]
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for sample in payloads:
        fits = [payloads[sample][channel][label] for label in BIN_LABELS]
        x = [value + (0 if label is not None else offsets[sample]) for value in centers]
        plot_available_fits(ax, x, fits, color=colors.get(sample, "#0072B2"), label=label if label is not None else SAMPLE_LABELS[sample])
    ax.axhline(0.0, color="0.55", linewidth=0.8)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel(r"$\cos\theta_\tau$")
    ax.set_ylabel(r"$P_L^-$")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.suptitle(subtitle)
    fig.text(0.5, 0.015, "RAW generator records · generator-level tau-spin benchmark · statistical uncertainties only",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_inclusive(payloads: dict, path: Path, *, label: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    channels = ("pi", "rho", "combined")
    labels = (r"$\pi\nu$", r"$\rho\nu$", r"$\pi+\rho$")
    colors = {"KKMC": "#0072B2", "P8": "#D55E00", "W": "#009E73"}
    offsets = {"KKMC": -0.18, "P8": 0.0, "W": 0.18}
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for sample in payloads:
        fits = [payloads[sample][channel]["inclusive"] for channel in channels]
        x = [index + (0 if label is not None else offsets[sample]) for index in range(3)]
        plot_available_fits(ax, x, fits, color=colors.get(sample, "#0072B2"), label=label if label is not None else SAMPLE_LABELS[sample])
    ax.axhline(0.0, color="0.55", linewidth=0.8)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(*((-1.05, 1.05) if label is not None else (-0.65, 0.4)))
    ax.set_ylabel(r"Inclusive $P_L^-$")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    fig.suptitle("Inclusive longitudinal polarization by decay channel")
    fig.text(0.5, 0.015, "RAW generator records · generator-level tau-spin benchmark · statistical uncertainties only",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def validate_sample_payload(sample: str, payload: dict) -> None:
    if payload["sample"] != sample:
        raise ValueError(f"sample mismatch for {sample}")
    if payload["physics_implementation_hashes"] != FROZEN_HASHES:
        raise RuntimeError(f"physics hash mismatch for {sample}")
    if payload["bin_edges"] != list(BIN_EDGES):
        raise RuntimeError(f"binning mismatch for {sample}")
    # Older sample JSONs used NaN for the one-event pion diagnostic.
    for fit in payload["pi"].values():
        diagnostic = fit.get("stat_error_3mean")
        if diagnostic is not None and math.isnan(diagnostic):
            fit["stat_error_3mean"] = None


def summarize_one_sample(args) -> int:
    source_hashes()
    payload = json.loads(args.input.read_text())
    sample = payload["sample"]
    validate_sample_payload(sample, payload)
    label = args.label if args.label is not None else payload["sample_label"]
    labels = (*BIN_LABELS, "inclusive")
    channels = ("pi", "rho", "combined")
    internal = {bin_label: difference(payload["pi"][bin_label], payload["rho"][bin_label])
                for bin_label in labels}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    names = ["summary.json", "channel_yields.csv", "pi_rho_internal_consistency.csv",
             "pl_inclusive_summary.csv", "pl_inclusive_channel_summary.png"]
    names.extend(f"pl_{channel}.{suffix}" for channel in channels for suffix in ("csv", "png"))
    if any((out / name).exists() or (out / name).is_symlink() for name in names):
        raise FileExistsError(f"Single-sample output already exists in {out}")
    counts = payload["channel_counts"]
    valid = counts["valid_tau_pairs"]
    census = {"sample": sample, **counts}
    for channel, count_key in zip(channels, ("pi_nu_clean", "rho_nu_clean", "pi_rho_usable_total"), strict=True):
        census[f"{channel}_fraction_valid"] = counts[count_key] / valid if valid else None
    summary = {"presentation_label": label, "sample": payload, "channel_census": census,
               "pi_rho_internal_consistency": internal}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    write_csv(out / "channel_yields.csv", list(census), [census])
    consistency = [
        {"bin": bin_label, "P_pi": payload["pi"][bin_label]["p_hat"],
         "P_rho": payload["rho"][bin_label]["p_hat"], **internal[bin_label]}
        for bin_label in labels
    ]
    write_csv(out / "pi_rho_internal_consistency.csv", list(consistency[0]), consistency)
    inclusive = []
    for channel in channels:
        rows = []
        for bin_label in labels:
            fit = payload[channel][bin_label]
            rows.append({"sample": sample, "channel": channel, "bin": bin_label, "N": fit["n"],
                         "P_L": fit["p_hat"], "interval_low": fit["interval_low"],
                         "interval_high": fit["interval_high"]})
        write_csv(out / f"pl_{channel}.csv", list(rows[0]), rows)
        inclusive.append(rows[-1])
        plot_channels({sample: payload}, channel, out / f"pl_{channel}.png",
                      f"Longitudinal polarization · {channel}", label=label)
    write_csv(out / "pl_inclusive_summary.csv", list(inclusive[0]), inclusive)
    plot_inclusive({sample: payload}, out / "pl_inclusive_channel_summary.png", label=label)
    return 0


def summarize(args) -> int:
    source_hashes()
    payloads = {
        "KKMC": json.loads(args.kkmc.read_text()),
        "P8": json.loads(args.pythia8.read_text()),
        "W": json.loads(args.whizard.read_text()),
    }
    for sample, payload in payloads.items():
        validate_sample_payload(sample, payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    internal = {}
    for sample in SAMPLES:
        internal[sample] = {}
        for label in (*BIN_LABELS, "inclusive"):
            internal[sample][label] = difference(
                payloads[sample]["pi"][label], payloads[sample]["rho"][label],
            )
    pairwise = {}
    for channel in ("pi", "rho", "combined"):
        pairwise[channel] = {}
        for label in (*BIN_LABELS, "inclusive"):
            pairwise[channel][label] = {
                "KKMC-P8": difference(payloads["KKMC"][channel][label], payloads["P8"][channel][label]),
                "KKMC-W": difference(payloads["KKMC"][channel][label], payloads["W"][channel][label]),
                "P8-W": difference(payloads["P8"][channel][label], payloads["W"][channel][label]),
            }
    summary = {
        "schema_version": "tau_spin_raw_three_mc_summary_v1",
        "reporting_order": ["pi", "rho", "pi_vs_rho", "combined", "inclusive"],
        "samples": payloads,
        "pi_rho_internal_consistency": internal,
        "mc_pairwise_differences": pairwise,
        "physics_implementation_hashes": FROZEN_HASHES,
    }
    (args.output_dir / "tau_spin_raw_three_mc_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )

    yield_rows = []
    for sample in SAMPLES:
        counts = payloads[sample]["channel_counts"]
        row = {"sample": sample, **counts}
        valid = counts["valid_tau_pairs"]
        row["pi_fraction_valid"] = counts["pi_nu_clean"] / valid if valid else None
        row["rho_fraction_valid"] = counts["rho_nu_clean"] / valid if valid else None
        row["combined_fraction_valid"] = counts["pi_rho_usable_total"] / valid if valid else None
        yield_rows.append(row)
    write_csv(args.output_dir / "channel_yields.csv", list(yield_rows[0]), yield_rows)

    for channel, filename in (("pi", "pl_pi_three_mc.csv"), ("rho", "pl_rho_three_mc.csv"), ("combined", "pl_pi_rho_three_mc.csv")):
        rows = []
        for label in (*BIN_LABELS, "inclusive"):
            for sample in SAMPLES:
                fit = payloads[sample][channel][label]
                rows.append({"channel": channel, "bin": label, "sample": sample,
                             "N": fit["n"], "P_L": fit["p_hat"],
                             "interval_low": fit["interval_low"],
                             "interval_high": fit["interval_high"],
                             "err_low": fit["err_low"], "err_high": fit["err_high"]})
        write_csv(args.output_dir / filename, list(rows[0]), rows)

    consistency_rows = []
    for sample in SAMPLES:
        for label in (*BIN_LABELS, "inclusive"):
            row = internal[sample][label]
            consistency_rows.append({"sample": sample, "bin": label,
                "P_pi": payloads[sample]["pi"][label]["p_hat"],
                "P_rho": payloads[sample]["rho"][label]["p_hat"], **row})
    write_csv(args.output_dir / "pi_rho_internal_consistency.csv", list(consistency_rows[0]), consistency_rows)

    inclusive_rows = []
    for sample in SAMPLES:
        for channel in ("pi", "rho", "combined"):
            fit = payloads[sample][channel]["inclusive"]
            inclusive_rows.append({"sample": sample, "channel": channel, "N": fit["n"],
                                   "P_L": fit["p_hat"], "interval_low": fit["interval_low"],
                                   "interval_high": fit["interval_high"]})
    write_csv(args.output_dir / "pl_inclusive_summary.csv", list(inclusive_rows[0]), inclusive_rows)

    plot_channels(payloads, "pi", args.output_dir / "pl_pi_three_mc.png",
                  r"$P_L^-(\cos\theta_\tau)$ — $\pi\nu$ only")
    plot_channels(payloads, "rho", args.output_dir / "pl_rho_three_mc.png",
                  r"$P_L^-(\cos\theta_\tau)$ — $\rho\nu$ only")
    plot_channels(payloads, "combined", args.output_dir / "pl_pi_rho_three_mc.png",
                  r"$P_L^-(\cos\theta_\tau)$ — $\pi+\rho$ combined")
    plot_inclusive(payloads, args.output_dir / "pl_inclusive_channel_summary.png")
    print(f"wrote summary, six CSV tables, and four plots under {args.output_dir}")
    return 0


def main() -> int:
    args = parser().parse_args()
    if args.command == "sample":
        return analyze_sample(args)
    if args.command == "summarize_one_sample":
        return summarize_one_sample(args)
    return summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
