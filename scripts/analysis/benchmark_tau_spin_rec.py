#!/usr/bin/env python3
"""REC::MCParticles-only pi/rho longitudinal tau-spin benchmark."""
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

import yaml
from podio import root_io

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
    records_from_event,
    records_from_hepmc_event,
    records_from_stdhep_event,
    tau_minus_longitudinal_axis_in_rest,
    tau_minus_pi_nu_observables,
)


BIN_LABELS = ("[-1,-0.5)", "[-0.5,0)", "[0,0.5)", "[0.5,1]")
THRESHOLD = 2.0e-4


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate", help="validate matched raw and REC observables")
    gate.add_argument("--config", required=True, type=Path)
    gate.add_argument("--sample", required=True, choices=("P8", "W"))
    gate.add_argument("--output-json", required=True, type=Path)
    gate.add_argument("--minimum-events", type=int, default=20)
    gate.add_argument("--maximum-events", type=int, default=100)
    gate.add_argument("--minimum-examples", type=int, default=3)

    analyze = sub.add_parser("analyze", help="analyze one configured REC sample")
    analyze.add_argument("--config", required=True, type=Path)
    analyze.add_argument("--sample", required=True, choices=("KKMCee", "P8", "W"))
    analyze.add_argument("--output-json", required=True, type=Path)
    analyze.add_argument("--max-events", type=int)

    summary = sub.add_parser("summarize", help="build common tables and plots")
    summary.add_argument("--config", required=True, type=Path)
    summary.add_argument("--input-dir", required=True, type=Path)
    summary.add_argument("--output-dir", required=True, type=Path)
    return result


def load_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    if data.get("schema_version") != "tau_spin_benchmark_rec_v1":
        raise ValueError("unsupported tau-spin benchmark config")
    return data


def source_hash(name: str) -> str:
    path = REPO / "modules/fcc_tau_spin.py"
    source = path.read_text()
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    return hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest()


def bin_index(value: float, edges: tuple[float, ...]) -> int:
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        if low <= value < high or (index == len(edges) - 2 and value == high):
            return index
    raise ValueError(f"cos(theta_tau) outside frozen bins: {value}")


def unit_spatial(vector: FourMomentum) -> tuple[float, float, float]:
    norm = math.sqrt(vector.px**2 + vector.py**2 + vector.pz**2)
    if norm == 0.0:
        raise ValueError("zero polarimetric spatial norm")
    return (vector.px / norm, vector.py / norm, vector.pz / norm)


def rho_h_l(particles, minus, plus, decay) -> float:
    tau_minus = particles[minus.terminal_index]
    h_lab = polarimetric_rho_nu(
        tau_minus.momentum,
        particles[decay.charged_pion_index].momentum,
        particles[decay.neutral_pion_index].momentum,
        particles[decay.neutrino_index].momentum,
        tau_minus.pdg,
    )
    h_rest = boost_four_vector(h_lab, tau_minus.momentum, to_rest=True)
    direction = unit_spatial(h_rest)
    axis = tau_minus_longitudinal_axis_in_rest(
        tau_minus.momentum, particles[plus.terminal_index].momentum,
    )
    value = sum(left * right for left, right in zip(direction, axis))
    if abs(value) > 1.0 + 1.0e-12:
        raise ValueError(f"unphysical rho h_L={value}")
    return max(-1.0, min(1.0, value))


def observables(particles) -> dict:
    beam_minus, beam_plus = find_beams(particles)
    minus, plus = find_tau_pair(particles)
    tau_minus = particles[minus.terminal_index]
    tau_plus = particles[plus.terminal_index]
    cosine = cos_theta_tau_minus(
        beam_minus.momentum, tau_minus.momentum, tau_plus.momentum,
    )
    pi_decay = inspect_terminal_decay(particles, minus)
    rho_decay = inspect_terminal_rho_decay(particles, minus)
    pi_h = None
    rho_h = None
    if pi_decay.classification == "pi_nu_clean":
        pi_h = tau_minus_pi_nu_observables(
            beam_minus.momentum, tau_minus.momentum, tau_plus.momentum,
            particles[pi_decay.pion_index].momentum,
        ).h_l
    if rho_decay.classification == "rho_nu_clean":
        rho_h = rho_h_l(particles, minus, plus, rho_decay)
    return {
        "beam_pdgs": (beam_minus.pdg, beam_plus.pdg),
        "minus_copies": len(minus.copies),
        "plus_copies": len(plus.copies),
        "cos_theta_tau": cosine,
        "pi_class": pi_decay.classification,
        "rho_class": rho_decay.classification,
        "pi_daughters": tuple(sorted(pi_decay.daughter_pdgs)),
        "rho_products": tuple(sorted(rho_decay.final_pdgs)),
        "pi_h_l": pi_h,
        "rho_h_l": rho_h,
        "pi_decay": pi_decay,
        "rho_decay": rho_decay,
    }


def delta_summary(values: list[float]) -> dict:
    absolute = [abs(value) for value in values]
    return {
        "N": len(values),
        "max_abs": max(absolute) if absolute else None,
        "median_abs": statistics.median(absolute) if absolute else None,
    }


def iter_hepmc(path: Path):
    import pyhepmc
    with pyhepmc.open(str(path)) as events:
        for event in events:
            yield records_from_hepmc_event(event)


def iter_stdhep(path: Path):
    from pyLCIO.io.StdHepReader import StdHepReader
    with tempfile.TemporaryDirectory(prefix="tau_spin_stdhep_", dir="/tmp") as temporary:
        read_path = Path(temporary) / path.name.removesuffix(".gz")
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as source, read_path.open("wb") as target:
                shutil.copyfileobj(source, target)
        else:
            shutil.copy2(path, read_path)
        reader = StdHepReader(str(read_path))
        try:
            number_of_events = int(reader.getNumberOfEvents())
            for _ in range(number_of_events):
                yield records_from_stdhep_event(next(reader))
        finally:
            reader.__close__()


def run_gate(args) -> int:
    config = load_config(args.config)
    gate = config["samples"][args.sample]["raw_gate"]
    raw_path = Path(gate["raw"])
    rec_path = Path(gate["rec"])
    for path in (raw_path, rec_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    raw_events = iter_hepmc(raw_path) if gate["raw_format"] == "hepmc" else iter_stdhep(raw_path)
    rec_events = iter(root_io.Reader(str(rec_path)).get("events"))
    deltas = {"cos_theta_tau": [], "pi_h_l": [], "rho_h_l": []}
    counts = {
        "events": 0, "structure_mismatches": 0,
        "pi_examples": 0, "rho_examples": 0,
        "pi_selection_mismatches": 0, "rho_selection_mismatches": 0,
    }
    examples = []
    for index in range(args.maximum_events):
        try:
            raw = observables(next(raw_events))
            rec = observables(records_from_event(next(rec_events)))
        except StopIteration as exc:
            raise IndexError(f"raw/REC ended during gate at event {index}") from exc
        counts["events"] += 1
        structure_equal = (
            raw["beam_pdgs"] == rec["beam_pdgs"]
            and raw["minus_copies"] == rec["minus_copies"]
            and raw["plus_copies"] == rec["plus_copies"]
            and raw["pi_daughters"] == rec["pi_daughters"]
            and raw["rho_products"] == rec["rho_products"]
        )
        counts["structure_mismatches"] += int(not structure_equal)
        pi_equal = raw["pi_class"] == rec["pi_class"]
        rho_equal = raw["rho_class"] == rec["rho_class"]
        counts["pi_selection_mismatches"] += int(not pi_equal)
        counts["rho_selection_mismatches"] += int(not rho_equal)
        deltas["cos_theta_tau"].append(rec["cos_theta_tau"] - raw["cos_theta_tau"])
        for channel in ("pi", "rho"):
            if raw[f"{channel}_h_l"] is not None and rec[f"{channel}_h_l"] is not None:
                counts[f"{channel}_examples"] += 1
                deltas[f"{channel}_h_l"].append(
                    rec[f"{channel}_h_l"] - raw[f"{channel}_h_l"]
                )
        if len(examples) < 5:
            examples.append({
                "event": index,
                "structure_equal": structure_equal,
                "raw_pi_class": raw["pi_class"],
                "rec_pi_class": rec["pi_class"],
                "raw_rho_class": raw["rho_class"],
                "rec_rho_class": rec["rho_class"],
                "delta_cos_theta_tau": rec["cos_theta_tau"] - raw["cos_theta_tau"],
                "delta_pi_h_l": (
                    rec["pi_h_l"] - raw["pi_h_l"]
                    if raw["pi_h_l"] is not None and rec["pi_h_l"] is not None else None
                ),
                "delta_rho_h_l": (
                    rec["rho_h_l"] - raw["rho_h_l"]
                    if raw["rho_h_l"] is not None and rec["rho_h_l"] is not None else None
                ),
            })
        if (
            counts["events"] >= args.minimum_events
            and counts["pi_examples"] >= args.minimum_examples
            and counts["rho_examples"] >= args.minimum_examples
        ):
            break

    summaries = {name: delta_summary(values) for name, values in deltas.items()}
    passed = (
        counts["structure_mismatches"] == 0
        and counts["pi_selection_mismatches"] == 0
        and counts["rho_selection_mismatches"] == 0
        and counts["pi_examples"] >= args.minimum_examples
        and counts["rho_examples"] >= args.minimum_examples
        and all(
            summary["max_abs"] is not None and summary["max_abs"] < THRESHOLD
            for summary in summaries.values()
        )
    )
    payload = {
        "status": f"{args.sample}_RAW_REC_VALIDATED" if passed else f"{args.sample}_RAW_REC_MISMATCH",
        "sample": args.sample,
        "interface": "REC::MCParticles only",
        "raw": str(raw_path),
        "rec": str(rec_path),
        "threshold": THRESHOLD,
        "counts": counts,
        "deltas": summaries,
        "examples": examples,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if passed else 2


def resolve_inputs(sample: dict) -> list[dict]:
    rec = sample["rec"]
    if rec["kind"] == "single":
        return [{"source_id": sample["source_identity"], "path": rec["path"], "events": sample["available_events"]}]
    rows = []
    with Path(rec["path"]).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if rec.get("filter_column") and row[rec["filter_column"]] != rec["filter_value"]:
                continue
            rows.append({
                "source_id": row[rec["source_column"]],
                "path": row[rec["path_column"]],
                "events": int(row[rec["events_column"]]),
            })
    if rec.get("first_rows"):
        rows = rows[: int(rec["first_rows"])]
    return rows


def fit_summary(values: list[float]) -> dict:
    fit = fit_longitudinal_polarization(values)
    return {
        **asdict(fit),
        "err_low": fit.p_hat - fit.interval_low,
        "err_high": fit.interval_high - fit.p_hat,
        "mean_h_l": statistics.fmean(values),
    }


def pi_summary(values: list[float]) -> dict:
    result = fit_summary(values)
    result["P_3mean"] = 3.0 * statistics.fmean(values)
    result["P_3mean_stat"] = (
        3.0 * statistics.stdev(values) / math.sqrt(len(values))
        if len(values) > 1 else None
    )
    return result


def direct_pi_variant(particles, decay) -> bool:
    if decay.classification == "pi_nu_clean" or not decay.photon_indices:
        return False
    tau_pdg = particles[decay.terminal_tau_index].pdg
    allowed = {-211, 16, 22} if tau_pdg == 15 else {211, -16, 22}
    return (
        decay.pion_index is not None
        and decay.neutrino_index is not None
        and set(decay.daughter_pdgs).issubset(allowed)
    )


def run_analyze(args) -> int:
    config = load_config(args.config)
    sample = config["samples"][args.sample]
    inputs = resolve_inputs(sample)
    cap = min(sample["event_cap"], sample["available_events"])
    if args.max_events is not None:
        if args.max_events < 1:
            raise ValueError("--max-events must be positive")
        cap = min(cap, args.max_events)
    if sum(row["events"] for row in inputs) < cap:
        raise ValueError("configured REC inputs do not satisfy event cap")
    edges = tuple(float(value) for value in config["physics_contract"]["bins"])
    populations = {
        "pi": [[] for _ in range(4)],
        "rho": [[] for _ in range(4)],
    }
    counts = {
        "events_processed": 0, "valid_tau_pairs": 0, "invalid_tau_pairs": 0,
        "pi_nu_clean": 0, "rho_nu_clean": 0,
        "pi_direct_terminal_photon": 0, "rho_direct_terminal_photon": 0,
        "other": 0, "pi_rho_usable_total": 0,
    }
    used_inputs = []
    for row in inputs:
        if counts["events_processed"] >= cap:
            break
        path = Path(row["path"])
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
        before = counts["events_processed"]
        for event in root_io.Reader(str(path)).get("events"):
            if counts["events_processed"] >= cap:
                break
            counts["events_processed"] += 1
            particles = records_from_event(event)
            try:
                result = observables(particles)
            except (IndexError, ValueError):
                counts["invalid_tau_pairs"] += 1
                continue
            counts["valid_tau_pairs"] += 1
            index = bin_index(result["cos_theta_tau"], edges)
            pi_clean = result["pi_h_l"] is not None
            rho_clean = result["rho_h_l"] is not None
            if pi_clean and rho_clean:
                raise ValueError("pi and rho clean selections overlap")
            if pi_clean:
                counts["pi_nu_clean"] += 1
                populations["pi"][index].append(result["pi_h_l"])
            elif rho_clean:
                counts["rho_nu_clean"] += 1
                populations["rho"][index].append(result["rho_h_l"])
            elif direct_pi_variant(particles, result["pi_decay"]):
                counts["pi_direct_terminal_photon"] += 1
            elif result["rho_class"] == "rho_nu_with_direct_photon":
                counts["rho_direct_terminal_photon"] += 1
            else:
                counts["other"] += 1
        used_inputs.append({
            **row,
            "events_processed": counts["events_processed"] - before,
        })
    if counts["events_processed"] != cap:
        raise IndexError(f"expected {cap} events, processed {counts['events_processed']}")
    counts["pi_rho_usable_total"] = counts["pi_nu_clean"] + counts["rho_nu_clean"]
    if counts["valid_tau_pairs"]:
        for name in (
            "pi_nu_clean", "rho_nu_clean", "pi_direct_terminal_photon",
            "rho_direct_terminal_photon", "other", "pi_rho_usable_total",
        ):
            counts[f"{name}_fraction"] = counts[name] / counts["valid_tau_pairs"]

    channels = {"pi": {}, "rho": {}, "combined": {}}
    for index, label in enumerate(BIN_LABELS):
        pi_values = populations["pi"][index]
        rho_values = populations["rho"][index]
        channels["pi"][label] = pi_summary(pi_values)
        channels["rho"][label] = fit_summary(rho_values)
        channels["combined"][label] = {
            "N_pi": len(pi_values), "N_rho": len(rho_values),
            "N_total": len(pi_values) + len(rho_values),
            **fit_summary(pi_values + rho_values),
        }
    pi_all = [value for group in populations["pi"] for value in group]
    rho_all = [value for group in populations["rho"] for value in group]
    channels["pi"]["inclusive"] = pi_summary(pi_all)
    channels["rho"]["inclusive"] = fit_summary(rho_all)
    channels["combined"]["inclusive"] = {
        "N_pi": len(pi_all), "N_rho": len(rho_all),
        "N_total": len(pi_all) + len(rho_all),
        **fit_summary(pi_all + rho_all),
    }
    payload = {
        "schema_version": "tau_spin_rec_sample_v1",
        "sample": args.sample,
        "display_label": sample["display_label"],
        "generator": sample["generator"],
        "interface": "REC::MCParticles only",
        "event_cap": sample["event_cap"],
        "available_events": sample["available_events"],
        "events_selected": cap,
        "source_identity": sample["source_identity"],
        "provenance_source": sample["provenance_source"],
        "rec_inputs": used_inputs,
        "raw_vs_rec_validation": sample["raw_gate"],
        "physics_contract": config["physics_contract"],
        "observed_source_hashes": {
            name: source_hash(name) for name in (
                "polarimetric_pi_nu", "polarimetric_rho_nu",
                "fit_longitudinal_polarization",
            )
        },
        "counts": counts,
        "channels": channels,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"{args.sample}: events={cap} valid={counts['valid_tau_pairs']} "
        f"pi={counts['pi_nu_clean']} rho={counts['rho_nu_clean']} "
        f"combined={counts['pi_rho_usable_total']}"
    )
    return 0


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval_text(row: dict) -> str:
    return f"{row['p_hat']:.6f} [{row['interval_low']:.6f},{row['interval_high']:.6f}]"


def plot_channels(samples: list[dict], output: Path, channel: str, title: str) -> None:
    import matplotlib.pyplot as plt
    centers = (-0.75, -0.25, 0.25, 0.75)
    colors = ("#1f77b4", "#d62728", "#2ca02c")
    offsets = (-0.035, 0.0, 0.035)
    fig, axis = plt.subplots(figsize=(8.4, 5.8))
    for sample, color, offset in zip(samples, colors, offsets):
        rows = [sample["channels"][channel][label] for label in BIN_LABELS]
        axis.errorbar(
            [value + offset for value in centers],
            [row["p_hat"] for row in rows],
            yerr=[
                [row["err_low"] for row in rows],
                [row["err_high"] for row in rows],
            ],
            marker="o", linestyle="-", linewidth=1.4, capsize=3,
            color=color, label=sample["display_label"],
        )
    axis.axhline(0.0, color="0.45", linewidth=0.8)
    axis.set_xlim(-1.02, 1.02)
    axis.set_ylim(-1.05, 1.05)
    axis.set_xlabel(r"$\cos\theta_\tau$")
    axis.set_ylabel(r"$P_L^-$")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.text(
        0.5, 0.015,
        "REC::MCParticles only · generator-level tau-spin benchmark · "
        "statistical/profile uncertainties only",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_inclusive(samples: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt
    channels = ("pi", "rho", "combined")
    labels = (r"$\pi\nu$", r"$\rho\nu$", r"$\pi+\rho$")
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    fig, axis = plt.subplots(figsize=(8.4, 5.8))
    for sample_index, sample in enumerate(samples):
        for channel_index, (channel, label, color) in enumerate(zip(channels, labels, colors)):
            row = sample["channels"][channel]["inclusive"]
            x = sample_index + (channel_index - 1) * 0.18
            axis.errorbar(
                x, row["p_hat"],
                yerr=[[row["err_low"]], [row["err_high"]]],
                fmt="o", capsize=3, color=color,
                label=label if sample_index == 0 else None,
            )
    axis.axhline(0.0, color="0.45", linewidth=0.8)
    axis.set_xticks(range(len(samples)), [sample["display_label"] for sample in samples])
    axis.set_ylim(-1.05, 1.05)
    axis.set_ylabel(r"inclusive $P_L^-$")
    axis.set_title("Inclusive longitudinal polarization by decay channel")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncols=3)
    fig.text(
        0.5, 0.015,
        "REC::MCParticles only · generator-level tau-spin benchmark · "
        "statistical/profile uncertainties only",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_summarize(args) -> int:
    config = load_config(args.config)
    samples = [
        json.loads((args.input_dir / f"{name.lower()}_rec_tau_spin.json").read_text())
        for name in ("KKMCee", "P8", "W")
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    yields = []
    channel_rows = {name: [] for name in ("pi", "rho", "combined")}
    inclusive_rows = []
    consistency = {}
    for sample in samples:
        counts = sample["counts"]
        yields.append({
            "sample": sample["display_label"],
            **{name: counts[name] for name in (
                "events_processed", "valid_tau_pairs", "invalid_tau_pairs",
                "pi_nu_clean", "rho_nu_clean", "pi_direct_terminal_photon",
                "rho_direct_terminal_photon", "other", "pi_rho_usable_total",
            )},
        })
        for channel in channel_rows:
            for label in BIN_LABELS:
                row = sample["channels"][channel][label]
                channel_rows[channel].append({
                    "sample": sample["display_label"], "bin": label,
                    "N": row["n"], "N_pi": row.get("N_pi", ""),
                    "N_rho": row.get("N_rho", ""),
                    "P_hat": row["p_hat"], "interval_low": row["interval_low"],
                    "interval_high": row["interval_high"],
                })
        pi = sample["channels"]["pi"]["inclusive"]
        rho = sample["channels"]["rho"]["inclusive"]
        pi_sigma = 0.5 * (pi["err_low"] + pi["err_high"])
        rho_sigma = 0.5 * (rho["err_low"] + rho["err_high"])
        delta = pi["p_hat"] - rho["p_hat"]
        consistency[sample["sample"]] = {
            "P_pi": pi["p_hat"], "P_rho": rho["p_hat"],
            "delta_P_pi_minus_rho": delta,
            "approx_sigma": math.sqrt(pi_sigma**2 + rho_sigma**2),
            "approx_abs_z": abs(delta) / math.sqrt(pi_sigma**2 + rho_sigma**2),
            "bins": {},
        }
        for label in BIN_LABELS:
            p = sample["channels"]["pi"][label]
            r = sample["channels"]["rho"][label]
            ps = 0.5 * (p["err_low"] + p["err_high"])
            rs = 0.5 * (r["err_low"] + r["err_high"])
            denominator = math.sqrt(ps**2 + rs**2)
            consistency[sample["sample"]]["bins"][label] = {
                "delta_P_pi_minus_rho": p["p_hat"] - r["p_hat"],
                "approx_abs_z": abs(p["p_hat"] - r["p_hat"]) / denominator,
            }
        for channel in ("pi", "rho", "combined"):
            row = sample["channels"][channel]["inclusive"]
            inclusive_rows.append({
                "sample": sample["display_label"], "channel": channel,
                "N": row["n"], "N_pi": row.get("N_pi", ""),
                "N_rho": row.get("N_rho", ""),
                "P_hat": row["p_hat"], "interval_low": row["interval_low"],
                "interval_high": row["interval_high"],
            })

    summary = {
        "schema_version": "tau_spin_rec_three_mc_summary_v1",
        "interface": "REC::MCParticles only",
        "samples": {sample["sample"]: sample for sample in samples},
        "pi_vs_rho_consistency": consistency,
        "inclusive_differences": {},
        "physics_contract": config["physics_contract"],
    }
    for channel in ("pi", "rho", "combined"):
        values = {
            sample["sample"]: sample["channels"][channel]["inclusive"]["p_hat"]
            for sample in samples
        }
        summary["inclusive_differences"][channel] = {
            "KKMCee_minus_P8": values["KKMCee"] - values["P8"],
            "KKMCee_minus_W": values["KKMCee"] - values["W"],
            "P8_minus_W": values["P8"] - values["W"],
        }
    (args.output_dir / "tau_spin_rec_three_mc_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    write_csv(args.output_dir / "channel_yields.csv", yields)
    write_csv(args.output_dir / "pl_pi_three_mc.csv", channel_rows["pi"])
    write_csv(args.output_dir / "pl_rho_three_mc.csv", channel_rows["rho"])
    write_csv(args.output_dir / "pl_pi_rho_three_mc.csv", channel_rows["combined"])
    write_csv(args.output_dir / "pl_inclusive_summary.csv", inclusive_rows)
    plot_channels(samples, args.output_dir / "pl_pi_three_mc.png", "pi", r"$P_L^-(\cos\theta_\tau)$ — $\pi\nu$ only")
    plot_channels(samples, args.output_dir / "pl_rho_three_mc.png", "rho", r"$P_L^-(\cos\theta_\tau)$ — $\rho\nu$ only")
    plot_channels(samples, args.output_dir / "pl_pi_rho_three_mc.png", "combined", r"$P_L^-(\cos\theta_\tau)$ — $\pi+\rho$")
    plot_inclusive(samples, args.output_dir / "pl_inclusive_channel_summary.png")
    print(json.dumps({
        "samples": [sample["sample"] for sample in samples],
        "outputs": [str(path) for path in sorted(args.output_dir.iterdir())],
    }, indent=2))
    return 0


def main() -> int:
    args = parser().parse_args()
    if args.command == "gate":
        return run_gate(args)
    if args.command == "analyze":
        return run_analyze(args)
    if args.command == "summarize":
        return run_summarize(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
