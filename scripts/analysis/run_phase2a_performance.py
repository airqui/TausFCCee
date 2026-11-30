#!/usr/bin/env python3
"""Measure initial reconstruction and tau topology observables from validated V2 products."""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from podio.root_io import Reader
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules.fcc_mc_comparison import (  # noqa: E402
    _visible_signature, classify_terminal_tau, kine_particle, object_index,
    performance_residuals, quantile_summary, strict_outcome, write_csv,
)
from modules.fcc_truth_definitions import selected_truth_particle  # noqa: E402
from modules.fcc_workflow_interface import (  # noqa: E402
    authoritative_event_key, load_product_manifest, read_association_table,
)

SPECIES = {
    11: "electron", 13: "muon", 211: "charged pion", 321: "charged kaon",
    2212: "proton", 22: "photon", 130: "K0L", 2112: "neutron",
}
METHODS = ("L_direct", "L_ancestor")
KAONS = {130, 310, 311, 321}
MOMENTUM_BINS = [0, 0.2, 0.5, 1, 2, 5, 10, 20, 50, math.inf]
COSTHETA_BINS = np.linspace(-1, 1, 11)
MULTIPLICITIES = ("pfos", "charged_pfos", "neutral_pfos", "positive_pfos", "negative_pfos", "net_charge")
KEY_FIELDS = ("sample", "source_file_id", "event_in_file")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_artifact(artifact, base=Path(".")):
    path = base / artifact["uri"]
    if digest(path) != artifact["checksum"]["value"]:
        raise ValueError(f"Input checksum mismatch: {path}")
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def species(particle):
    pdg = abs(int(particle.getPDG()))
    if pdg in SPECIES:
        return SPECIES[pdg]
    if pdg > 100:
        return "other charged hadron" if particle.getCharge() else "other neutral hadron"
    return "other"


def per_event_assignments(entry, base=Path(".")):
    direct, ancestor = ({}, {})
    rec = (base / entry["rec"]["uri"]).resolve()
    checked_sources = set()
    for level, index in (("direct", direct), ("ancestor", ancestor)):
        path = verify_artifact(entry[f"{level}_assignment"], base)
        for row in read_association_table(path, level).to_pylist():
            require(row["source_file_id"] == entry["source_file_id"], f"Foreign source in {path}")
            if level == "direct":
                source = row["source_file"]
                if source not in checked_sources:
                    require((base / source).resolve() == rec, f"Foreign REC in {path}")
                    checked_sources.add(source)
            else:
                require(row["sample"] == entry["sample"], f"Foreign sample in {path}")
            key = row["event_in_file"], row["pfo_index"]
            require(key not in index, f"Duplicate PFO key {key} in {path}")
            index[key] = row
    require(direct.keys() == ancestor.keys(), "L_direct and L_ancestor keys differ")
    by_event = defaultdict(dict)
    for (event, pfo), drow in direct.items():
        arow = ancestor[event, pfo]
        require((drow["assigned_mc_index"], drow["truthlink_status"]) ==
                (arow["direct_mc_index"], arow["direct_status"]), f"Inconsistent L values at {(event, pfo)}")
        by_event[event][pfo] = (drow, arow)
    return by_event


def generator_descendants(daughters, root):
    found = set()
    pending = list(daughters[root])
    while pending:
        index = pending.pop()
        if index not in found:
            found.add(index)
            pending.extend(daughters[index])
    require(root not in found, "Cycle returning to a terminal generator tau")
    return found


def tau_rows(mc, selected, ancestor_groups, event, record_decay=None):
    daughters = [[object_index(child) for child in obj.getDaughters() if not child.isCreatedInSimulation()]
                 for obj in mc]
    pdgs = [abs(int(obj.getPDG())) for obj in mc]
    indices = [i for i, obj in enumerate(mc) if pdgs[i] == 15 and not obj.isCreatedInSimulation()
               and not any(pdgs[child] == 15 for child in daughters[i])]
    decays = {i: generator_descendants(daughters, i) for i in indices}
    owners = Counter(idx for descendants in decays.values() for idx in descendants & selected)
    for index, descendants in decays.items():
        leaves, _ = _visible_signature(mc, daughters, index)
        prongs = [i for i in leaves if mc[i].getCharge()]
        visible = descendants & selected
        exclusive = {i for i in visible if owners[i] == 1}
        groups = [ancestor_groups.get(i, ()) for i in exclusive]
        # PFO multiplicities here count exported L_ancestor ownership.
        row = {
            **event, "tau_index": index, "tau_pdg": int(mc[index].getPDG()),
            "category": classify_terminal_tau(mc, daughters, index),
            "charged_prongs": len(prongs), "pi0_in_topology": sum(pdgs[i] == 111 for i in leaves),
            "single_charged_pion": len(prongs) == 1 and pdgs[prongs[0]] == 211,
            "has_kaon_in_tree": any(pdgs[i] in KAONS for i in descendants),
            "selected_truth_descendants": len(visible), "shared_visible_descendants": len(visible - exclusive),
            "exclusive_selected_truth": len(exclusive),
            "selected_photons": sum(pdgs[i] == 22 for i in visible),
            "linked_pfos": sum(len(group) for group in groups),
            "truth_with_accepted_match": sum(strict_outcome(group)[0] == "associated_unique" for group in groups),
        }
        if record_decay is not None:
            record_decay(row, mc, exclusive, descendants)
        yield row


def response_row(event, index, truth, pfo_index, reco):
    truth_kine, reco_kine = kine_particle(truth), kine_particle(reco)
    if truth_kine["energy"] <= 0 or reco_kine["p"] <= 0 or reco_kine["energy"] <= 0:
        return None
    values = {f"{side}_{field}": value for side, kine in (("truth", truth_kine), ("reco", reco_kine))
              for field, value in kine.items()}
    return {**event, "truth_index": index, "pfo_index": pfo_index, "species": species(truth),
            "charge_class": "charged" if truth.getCharge() else "photon",
            "p_ratio": reco_kine["p"] / truth_kine["p"], "energy_ratio": reco_kine["energy"] / truth_kine["energy"],
            **values, **performance_residuals(values)}


def collect(manifest, verification, base=Path("."), observer=None, *, ancestor_only=False):
    events, truths, taus, responses = [], [], [], []
    pfo_stats, status = Counter(), Counter()
    split_counts = Counter()
    for entry in manifest["products"]:
        source, sample = entry["source_file_id"], entry["sample"]
        receipt = json.loads(verify_artifact(entry["validation"]["receipts"]["associations"], base).read_text())
        require(receipt["status"] == "PASS", f"Association receipt failed for {source}")
        assignments = per_event_assignments(entry, base)
        reader = Reader(str(verify_artifact(entry["rec"], base)))
        for ordinal, (frame, prior) in enumerate(zip(reader.get("events"), receipt["events"], strict=True)):
            event = dict(zip(KEY_FIELDS, authoritative_event_key(sample, source, ordinal)))
            require(all(prior[key] == event[key] for key in KEY_FIELDS), f"Event receipt does not match {event}")
            mc, pfos = (list(frame.get(name)) for name in ("MCParticles", "PandoraPFOs"))
            selected = {i for i, obj in enumerate(mc) if selected_truth_particle(obj)}
            charges = [float(obj.getCharge()) for obj in pfos]
            event_pfos = assignments.pop(ordinal, {})
            require(len(pfos) == prior["pfos"] and set(event_pfos) == {object_index(pfo) for pfo in pfos},
                    f"REC and assignment PFO keys differ for {event}")
            require([object_index(pfo) for pfo in pfos] == list(range(len(pfos))), f"PFO indices in {event}")
            require(len(frame.get("RecoMCTruthLink")) == prior["raw_relations"], f"Raw relation count in {event}")
            events.append({**event, "pfos": len(pfos), "charged_pfos": sum(q != 0 for q in charges),
                           "neutral_pfos": sum(q == 0 for q in charges), "positive_pfos": sum(q > 0 for q in charges),
                           "negative_pfos": sum(q < 0 for q in charges), "net_charge": sum(charges),
                           "mc_visible": len(selected), "reco_mc_relations": prior["raw_relations"]})
            positive_raw = defaultdict(set)
            raw_pfos = set()
            for link in frame.get("RecoMCTruthLink"):
                pfo, index = object_index(link.getFrom()), object_index(link.getTo())
                raw_pfos.add(pfo)
                if link.getWeight() > 0:
                    positive_raw[pfo].add(index)
            pfo_stats["raw_multiple_positive_mc"] += sum(len(values) > 1 for values in positive_raw.values())
            pfo_stats["no_raw_relation"] += len(pfos) - len(raw_pfos)
            pfo_stats["no_positive_raw_relation"] += len(pfos) - len(positive_raw)
            if observer is not None:
                observer.event(event, mc, selected, pfos, event_pfos, positive_raw)

            direct_groups, ancestor_groups = defaultdict(list), defaultdict(list)
            for pfo, (drow, arow) in event_pfos.items():
                direct, ancestor = drow["assigned_mc_index"], arow["ancestor_mc_index"]
                status["L_ancestor", arow["ancestor_status"]] += 1
                if not ancestor_only:
                    status["L_direct", drow["truthlink_status"]] += 1
                    if direct is not None:
                        direct_groups[direct].append(drow)
                if ancestor is not None:
                    require(ancestor in selected, f"L_ancestor target outside selected truth in {event}")
                    ancestor_groups[ancestor].append(drow)
                require(pfo == drow["pfo_index"], f"Assignment ordinal mismatch in {event}")
            groups_by_method = [("L_ancestor", ancestor_groups)]
            if not ancestor_only:
                groups_by_method.insert(0, ("L_direct", direct_groups))
            for method, groups in groups_by_method:
                for index, linked in groups.items():
                    split_counts[method, species(mc[index]), len(linked)] += 1

            for index in sorted(selected):
                truth = mc[index]
                kine = kine_particle(truth)
                for method, groups in groups_by_method:
                    linked = groups.get(index, ())
                    outcome, pfo = strict_outcome(linked)
                    truths.append({**event, "truth_index": index, "pdg": int(truth.getPDG()),
                                   "species": species(truth), "p_gev": kine["p"], "costheta": kine["costheta"],
                                   "method": method, "pfo_multiplicity": len(linked),
                                   "outcome": outcome, "representative_pfo_index": pfo})
                    if method == "L_ancestor" and len(linked) == 1:
                        reco = pfos[pfo]
                        photon = truth.getPDG() == 22 and reco.getPDG() == 22 and reco.getCharge() == 0
                        same_charge = truth.getCharge() != 0 and truth.getCharge() == reco.getCharge()
                        if photon or same_charge:
                            row = response_row(event, index, truth, pfo, reco)
                            if row:
                                responses.append(row)
            taus.extend(tau_rows(mc, selected, ancestor_groups, event,
                                 None if observer is None else observer.decay))
        require(not assignments, f"Orphan event assignment in {source}")
        source_events = [row for row in events if row["source_file_id"] == source]
        require(len(source_events) == entry["event_count"] == verification["sources"][source]["events"],
                f"Source event count mismatch for {source}")
        require(sum(row["pfos"] for row in source_events) == verification["sources"][source]["pfos"],
                f"Source PFO count mismatch for {source}")
        print(f"Analyzed {source}: {len(source_events)} events", flush=True)
    return events, truths, taus, responses, pfo_stats, status, split_counts


def fraction(numerator, denominator):
    if denominator == 0:
        return {"numerator": numerator, "denominator": denominator, "fraction": None, "low68": None, "high68": None}
    value = numerator / denominator
    center = (numerator + 0.5) / (denominator + 1)
    width = math.sqrt(denominator * value * (1 - value) + 0.25) / (denominator + 1)
    return {"numerator": numerator, "denominator": denominator, "fraction": value,
            "low68": max(0.0, center - width), "high68": min(1.0, center + width)}


def matching_tables(truths, *, species_names=None, bins_by_variable=None, methods=METHODS):
    integrated, differential = [], []
    groups = defaultdict(list)
    for row in truths:
        groups[row["method"], row["species"]].append(row)
    names = species_names
    if names is None:
        names = [name for name in SPECIES.values() if any((method, name) in groups for method in methods)]
        names.extend(sorted({name for _, name in groups} - set(SPECIES.values())))
    variables = bins_by_variable or {"p_gev": MOMENTUM_BINS, "costheta": COSTHETA_BINS}
    for method, name in itertools.product(methods, names):
        rows = groups[method, name]
        outcomes = Counter(row["outcome"] for row in rows)
        integrated.append({"method": method, "species": name,
                           **fraction(outcomes["associated_unique"], len(rows)),
                           "with_any_assigned_pfo": sum(row["pfo_multiplicity"] > 0 for row in rows),
                           "ambiguous_representative": outcomes["ambiguous_multiple_pfo"],
                           "unmatched": outcomes["association_unmatched"]})
        for variable, bins in variables.items():
            values = [row[variable] for row in rows if row[variable] is not None]
            matched = [row[variable] for row in rows if row["outcome"] == "associated_unique"
                       and row[variable] is not None]
            total, _ = np.histogram(values, bins=bins)
            accepted, _ = np.histogram(matched, bins=bins)
            require(sum(total) == len(values) and sum(accepted) == len(matched), f"Histogram flow for {name}, {variable}")
            for low, high, count, passed in zip(bins[:-1], bins[1:], total, accepted, strict=True):
                differential.append({"method": method, "species": name, "variable": variable,
                                     "low": low, "high": high, **fraction(int(passed), int(count))})
            if variable == "phi_rad":
                differential.append({"method": method, "species": name, "variable": variable,
                                     "low": None, "high": None,
                                     **fraction(outcomes["associated_unique"] - len(matched), len(rows) - len(values))})
    return integrated, differential


def topology_table(taus):
    categories = defaultdict(list)
    for row in taus:
        categories["all terminal taus"].append(row)
        categories[row["category"]].append(row)
        if row["single_charged_pion"]:
            suffix = "with pi0" if row["pi0_in_topology"] else "without pi0"
            categories[f"one charged pion {suffix}"].append(row)
        if row["has_kaon_in_tree"]:
            categories["kaon anywhere in decay tree"].append(row)
    output = []
    for category, rows in sorted(categories.items()):
        matched = sum(row["truth_with_accepted_match"] for row in rows)
        visible = sum(row["exclusive_selected_truth"] for row in rows)
        output.append({"category": category, **fraction(len(rows), len(taus)),
                       "mean_selected_visible": np.mean([row["selected_truth_descendants"] for row in rows]),
                       "mean_selected_photons": np.mean([row["selected_photons"] for row in rows]),
                       "mean_linked_pfos": np.mean([row["linked_pfos"] for row in rows]),
                       "exclusive_selected_truth": visible, "accepted_truth_matches": matched,
                       "accepted_truth_fraction": matched / visible if visible else None})
    return output


def response_tables(responses):
    groups = defaultdict(list)
    for row in responses:
        groups["all " + row["charge_class"]].append(row)
        groups[row["species"]].append(row)
    return [{"species": name, "observable": observable,
             **quantile_summary(row[observable] for row in rows)}
            for name, rows in sorted(groups.items()) for observable in
            ("p_ratio", "dp_over_p", "energy_ratio", "de_over_e", "angle3d_mrad", "dtheta_mrad")]


def save_plot(fig, output, name):
    fig.savefig(output / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_plots(output, sample, events, matching, differential, taus, responses):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    fig.suptitle(f"{sample} · all {len(events):,} validated events")
    max_pfos = max(row["pfos"] for row in events)
    for field, label in (("pfos", "All"), ("charged_pfos", "Charged"), ("neutral_pfos", "Neutral")):
        axes[0].hist([row[field] for row in events], bins=np.arange(max_pfos + 2) - .5, histtype="step", label=label)
    axes[0].set(xlabel="Pandora PFO multiplicity", ylabel="Events")
    axes[0].legend()
    limits = [row["net_charge"] for row in events]
    axes[1].hist(limits, bins=np.arange(math.floor(min(limits)), math.ceil(max(limits)) + 2) - .5)
    axes[1].set(xlabel="Net reconstructed charge [e]", ylabel="Events")
    max_mc = max(row["mc_visible"] for row in events)
    density = axes[2].hist2d([row["mc_visible"] for row in events], [row["pfos"] for row in events],
                            bins=[np.arange(max_mc + 2) - .5, np.arange(max_pfos + 2) - .5], cmin=1)
    axes[2].set(xlabel="MC-visible multiplicity (selected_truth_v1)", ylabel="Pandora PFO multiplicity")
    fig.colorbar(density[3], ax=axes[2], label="Events")
    save_plot(fig, output, "event_multiplicities.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    fig.suptitle(f"{sample} · selected MC truth, accepted representative PFO matches")
    integrated = [row for row in matching if row["species"] in SPECIES.values() and row["denominator"]]
    labels = list(dict.fromkeys(row["species"] for row in integrated))
    for method, shift in zip(METHODS, (-.14, .14), strict=True):
        rows = [row for row in integrated if row["method"] == method]
        values = [row["fraction"] for row in rows]
        axes[0].errorbar([labels.index(row["species"]) + shift for row in rows], values,
                         yerr=[[row["fraction"] - row["low68"] for row in rows],
                               [row["high68"] - row["fraction"] for row in rows]], fmt="o", label=method)
    axes[0].set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    axes[0].legend(fontsize="small")
    for ax, variable, label in zip(axes[1:], ("p_gev", "costheta"), ("Truth momentum [GeV]", r"Truth $\cos\theta$"), strict=True):
        for name in ("electron", "muon", "charged pion", "photon"):
            rows = [row for row in differential if row["method"] == "L_ancestor" and row["species"] == name
                    and row["variable"] == variable and row["denominator"] and math.isfinite(row["high"])]
            ax.plot([(row["low"] + row["high"]) / 2 for row in rows], [row["fraction"] for row in rows],
                    "o-", label=name, markersize=3)
        ax.set(xlabel=label, title="L_ancestor")
    axes[1].set_xscale("log")
    axes[2].legend(fontsize="small")
    for ax in axes:
        ax.set(ylabel="Accepted truth match fraction", ylim=(-.02, 1.05))
    save_plot(fig, output, "matching_by_species.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    fig.suptitle(f"{sample} · exclusive L_ancestor pairs, positive reconstructed p and E")
    for ax, kind, field, label in zip(axes, ("charged", "photon"), ("p_ratio", "energy_ratio"),
                                      ("p(PFO) / p(MC)", "E(PFO) / E(MC)"), strict=True):
        values = [row[field] for row in responses if row["charge_class"] == kind]
        bins = np.linspace(.2, 1.8, 81)
        counts, _ = np.histogram(values, bins=bins)
        ax.stairs(counts / len(values), bins)
        ax.set(xlabel=label, ylabel="Fraction of selected pairs per bin", yscale="log",
               title=f"{kind.capitalize()} · {len(values):,} pairs\n{len(values) - sum(counts):,} outside plotted range")
    save_plot(fig, output, "pfo_response.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    labels = sorted({row["category"] for row in taus})
    counts = Counter(row["category"] for row in taus)
    ax.barh([label.replace("_", " ") for label in labels], [counts[label] / len(taus) for label in labels])
    ax.set(xlabel="Fraction of terminal generator taus",
           title=f"{sample} · {len(taus):,} terminal generator taus, exclusive categories")
    save_plot(fig, output, "tau_decay_composition.png")


def write_report(path, summary, matching, topology, response):
    count = summary["counts"]
    coverage = summary["pfo_diagnostics"]
    sample, manifest = summary["sample"], summary["manifest"]
    lines = [
        "# Phase 2A reconstruction and tau-decay performance", "",
        f"**{sample}** · {count['events']:,} validated PYTHIA8 events at 91 GeV · ILD_FCCee_v01.", "",
        f"The [canonical V2 manifest]({os.path.relpath(manifest, path.parent)}) has SHA-256 "
        f"`{summary['manifest_sha256']}`. The manifest records the frozen Key4hep setup, "
        "package revisions, ILDConfig commit and geometry checksum.", "",
        "## Event and PFO multiplicity", "",
        f"The sample contains {count['pfos']:,} Pandora PFOs and {count['zero_pfo_events']} "
        f"zero-PFO events ({count['zero_pfo_events'] / count['events']:.3%}). "
        "All validated event keys enter the denominators. Charged PFOs have nonzero EDM4hep "
        "charge. Neutral PFOs have zero charge. Net charge sums the stored charges in units "
        "of the elementary charge. MC-visible counts use `selected_truth_v1`.", "",
        "| Per event | Mean | Median | 16th–84th percentile |", "| --- | ---: | ---: | ---: |",
    ]
    for name, row in summary["event_distributions"].items():
        lines.append(f"| {name.replace('_', ' ')} | {row['mean']:.3f} | {row['median']:.1f} | {row['q16']:.1f}–{row['q84']:.1f} |")
    lines.extend([
        "", "![Reconstructed and generator-level multiplicities](event_multiplicities.png)", "",
        "## Association coverage and matching", "",
        f"L_direct assigned {coverage['direct_assigned']:,} PFOs ({coverage['direct_assigned'] / count['pfos']:.3%}). "
        f"L_ancestor resolved {coverage['ancestor_resolved']:,} ({coverage['ancestor_resolved'] / count['pfos']:.3%}), "
        f"including {coverage['same_direct_selected']:,} retaining the direct MC target "
        f"({coverage['same_direct_selected'] / count['pfos']:.3%}) and "
        f"{coverage['promoted_unique_ancestor']:,} promoted to a stored ancestor "
        f"({coverage['promoted_unique_ancestor'] / count['pfos']:.3%}). "
        f"Unresolved ancestry accounts for {coverage['ancestor_unresolved']} PFOs.", "",
        f"There are {coverage['L_direct_multi_pfo_mc']:,} direct MC targets and "
        f"{coverage['L_ancestor_multi_pfo_mc']:,} resolved ancestor targets shared by multiple PFOs. "
        f"{coverage['raw_multiple_positive_mc']:,} PFOs have positive raw links to multiple distinct MC indices. "
        f"{coverage['no_raw_relation']:,} PFOs have no raw relation and "
        f"{coverage['no_positive_raw_relation']:,} have no positive-weight relation. "
        "These are link multiplicity diagnostics. Establishing physical splitting or merging requires "
        "topology and contribution studies, including simulation secondaries.", "",
        "The truth denominator is every MCParticle with generator status 1, momentum at least "
        "1e-10 GeV, and abs(PDG) outside 12, 14 and 16. No angular acceptance, momentum threshold "
        "above the numerical floor or detector-signal requirement was applied. Hadron species use "
        "absolute PDG except self-conjugate neutral states. The signed inventory is in "
        "`truth_pdg_inventory.csv`. Unstable resonances are excluded from the stable denominator "
        "by the status criterion. Pi0 enters the separate topology classification below.", "",
        "The numerator requires a unique representative under the maintained TausFCCee rule. "
        "When multiple PFOs point to one truth particle, track and cluster weight ranks determine "
        "the representative and exact ties remain ambiguous. The reported fractions measure "
        "association-based matching over all selected truth. A detector-efficiency measurement "
        "requires a separately defined fiducial and reconstructible denominator. Intervals are "
        "68.27% Wilson intervals and treat entries as independent. Statistical correlations "
        "within an event and all systematic effects are outside those intervals.", "",
        "| Selected species | MC particles | L_direct matched | L_ancestor matched | L_ancestor 68% interval |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    by_species = {(row["method"], row["species"]): row for row in matching}
    for name in dict.fromkeys(row["species"] for row in matching):
        direct, ancestor = (by_species[method, name] for method in METHODS)
        lines.append(f"| {name} | {ancestor['denominator']:,} | {direct['fraction']:.2%} | "
                     f"{ancestor['fraction']:.2%} | {ancestor['low68']:.2%}–{ancestor['high68']:.2%} |")
    lines.extend([
        "", "![Integrated and differential matching fractions](matching_by_species.png)", "",
        "The species plot shows the integrated fractions and two one-dimensional L_ancestor projections. "
        "The differential CSV contains both assignment methods and counts for the full momentum and angular ranges.",
        "", "## PFO momentum, energy and direction response", "",
        "Response requires exactly one PFO with the selected truth target in L_ancestor, "
        "positive truth and PFO energy, and nonzero PFO momentum. Charged pairs must have "
        "equal nonzero charge. Photon pairs require truth PDG 22 and a neutral PFO with "
        "PDG 22. No matching window was applied. The charged momentum measures the "
        "Pandora PFO response and the photon energy measures the selected photon-PFO response. "
        "The pair table includes ratios, signed residuals and the unsigned three-dimensional "
        "opening angle. Central-68 halfwidth is (q84 − q16) / 2.", "",
        "| Selection | Observable | Pairs | Median | Central-68 halfwidth |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for row in response:
        if row["species"] in {"all charged", "all photon"}:
            lines.append(f"| {row['species']} | {row['observable']} | {row['N']:,} | "
                         f"{row['median']:.5g} | {row['central68_halfwidth']:.5g} |")
    lines.extend([
        "", "![PFO momentum and energy response](pfo_response.png)", "",
        "## Terminal generator tau composition", "",
        "A terminal tau is a stored generator tau of either sign without a generator tau daughter. "
        "The maintained TausFCCee classification traverses generator daughters, omits neutrinos, "
        "and stops at status-1 particles, terminal nodes or explicit pi0. Pi0 supplies the topology "
        "label while its selected status-1 photons enter the visible-particle inventory. Photons "
        "attached to an earlier tau copy sit outside the terminal decay tree. Photon descendants "
        "inside that tree enter the status-1 inventory without inferring a radiation mechanism. "
        "The charged-pion and kaon rows overlap the exclusive categories. The kaon row includes "
        "charged and neutral kaons anywhere in the generator daughter tree.", "",
        "Per-tau associated PFO multiplicity counts L_ancestor targets among selected descendants of "
        "that terminal tau. Shared descendants are excluded from the ownership metric. "
        "The last column is the fraction of those exclusively owned truth particles with an "
        "accepted representative, using the same matching rule as above.", "",
        f"The denominator contains {count['terminal_generator_taus']:,} terminal generator taus. "
        f"There are {count['tau_events_with_two_opposite_sign_terminal_taus']:,} events with one "
        "terminal tau of each sign.", "",
        "| Category | Taus | Fraction (68% Wilson interval) | Mean selected visible | Mean linked PFOs | Selected truth matched |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in topology:
        matched = row["accepted_truth_fraction"]
        matched_text = "—" if matched is None else f"{matched:.2%}"
        lines.append(f"| {row['category'].replace('_', ' ')} | {row['numerator']:,} | "
                     f"{row['fraction']:.2%} ({row['low68']:.2%}–{row['high68']:.2%}) | "
                     f"{row['mean_selected_visible']:.2f} | {row['mean_linked_pfos']:.2f} | {matched_text} |")
    lines.extend([
        "", "![Terminal generator tau decay composition](tau_decay_composition.png)", "",
        "## Next analysis iteration", "",
        "Define fiducial and detector-signal requirements by species before estimating efficiencies. "
        "Use event-level resampling for the intervals and cross-check the low-momentum and forward bins. "
        "Inspect multi-PFO targets and raw contributors before interpreting splitting, merging or "
        "identification performance. The decay composition describes this PYTHIA8 sample. "
        "Precision branching-fraction comparisons, track-only and calorimeter-only resolution, "
        "and calibrated PID or CPID/TOF require separate studies.", "",
    ])
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--interface-receipt", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    verification = json.loads(args.interface_receipt.read_text())
    checksum = digest(manifest_path)
    require(verification["status"] == "PASS", "A passing TausFCCee interface receipt is required")
    require(verification["manifest_sha256_by_relative_path"]["products.yaml"] == checksum,
            "Interface receipt is for a different manifest SHA-256")
    manifest = load_product_manifest(manifest_path)
    require(manifest["manifest_status"] == "final_validated", "Expected a final validated manifest")
    require(verification["sample"] == manifest["sample"], "Manifest and interface receipt samples differ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    events, truths, taus, responses, diagnostics, status, splits = collect(manifest, verification)

    total_events = sum(entry["event_count"] for entry in manifest["products"])
    pfo_count = sum(row["pfos"] for row in events)
    empty = sorted(tuple(row[field] for field in KEY_FIELDS) for row in events if not row["pfos"])
    require(len({tuple(row[k] for k in KEY_FIELDS) for row in events}) == len(events) == total_events ==
            verification["event_keys"], "Duplicate or missing event keys")
    require(pfo_count == verification["pfo_keys"] and empty == list(map(tuple, verification["zero_pfo_event_keys"])),
            "PFO total or zero-PFO keys differ from interface validation")
    require(all(sum(n for (m, _), n in status.items() if m == method) == pfo_count for method in METHODS),
            "Association status totals differ from PFO count")
    require(all(row["pfos"] == row["charged_pfos"] + row["neutral_pfos"] and
                row["charged_pfos"] == row["positive_pfos"] + row["negative_pfos"] for row in events),
            "Charge partitions differ from PFO inventory")
    truth_count = sum(row["mc_visible"] for row in events)
    require(all(sum(row["method"] == method for row in truths) == truth_count for method in METHODS),
            "Selected truth totals differ from event inventory")
    coverage = {r["association_method"]: r["N_usable_truth_link"] for r in verification["coverage"]}
    for method in METHODS:
        require(sum(row["pfo_multiplicity"] for row in truths if row["method"] == method) ==
                coverage[method.replace("_", "")],
                f"{method} selected-truth coverage differs from the TausFCCee join")
    require(len({(*[row[k] for k in KEY_FIELDS], row["tau_index"]) for row in taus}) == len(taus),
            "Duplicate terminal tau identifiers")
    require(len({(*[row[k] for k in KEY_FIELDS], row["pfo_index"]) for row in responses}) == len(responses),
            "Response reuses a PFO")
    direct = status["L_direct", "assigned"]
    same, promoted = (status["L_ancestor", name] for name in ("same_direct_selected", "promoted_unique_ancestor"))
    diagnostics.update(direct_assigned=direct, direct_unassigned=pfo_count-direct,
                       same_direct_selected=same, promoted_unique_ancestor=promoted,
                       ancestor_resolved=same+promoted, ancestor_unresolved=pfo_count-same-promoted)
    require(diagnostics["ancestor_unresolved"] == verification["unresolved_ancestry"],
            "Unresolved ancestry count differs from interface validation")
    for method in METHODS:
        diagnostics[f"{method}_multi_pfo_mc"] = sum(
            n for (m, _, multiplicity), n in splits.items() if m == method and multiplicity > 1)

    matching, differential = matching_tables(truths)
    topology, response = topology_table(taus), response_tables(responses)
    signed_pdg = Counter((row["pdg"], row["species"]) for row in truths if row["method"] == METHODS[0])
    require(not any(pdg == 111 for pdg, _ in signed_pdg), "Selected truth contains stable pi0; inspect generator convention")
    event_hist = [(field, Counter(row[field] for row in events)) for field in (*MULTIPLICITIES, "mc_visible")]
    joint_hist = Counter((row["mc_visible"], row["pfos"]) for row in events)
    for name, rows in (
        ("event_multiplicity", [{"observable": field, "value": v, "events": n, "fraction": n / total_events}
                                for field, hist in event_hist for v, n in sorted(hist.items())]),
        ("visible_vs_pfo_multiplicity", [{"mc_visible": truth, "pfos": reco, "events": n}
                                        for (truth, reco), n in sorted(joint_hist.items())]),
        ("pfo_diagnostics", [{"diagnostic": name, "count": n,
                              "fraction_of_pfos": n / pfo_count if not name.endswith("_multi_pfo_mc") else None}
                             for name, n in sorted(diagnostics.items())]),
        ("association_status", [{"method": m, "status": s, **fraction(n, pfo_count)}
                                for (m, s), n in sorted(status.items())]),
        ("pfo_multiplicity_by_mc_species", [{"method": method, "species": name, "pfos_per_mc": size, "mc_targets": n}
                                            for (method, name, size), n in sorted(splits.items())]),
        ("truth_pdg_inventory", [{"pdg": pdg, "species": name, "selected": n}
                                 for (pdg, name), n in sorted(signed_pdg.items())]),
        ("species_matching", matching), ("differential_matching", differential),
        ("pfo_response_summary", response), ("tau_decay_composition", topology),
    ):
        write_csv(out / f"{name}.csv", rows)

    for name, rows in (("event_inventory", events), ("truth_matching", truths),
                       ("terminal_tau_inventory", taus), ("exclusive_pfo_response", responses)):
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, out / f"{name}.parquet")
        require(pq.ParquetFile(out / f"{name}.parquet").metadata.num_rows == len(rows), f"Parquet write mismatch for {name}")
    tau_event_signs = Counter((tuple(row[k] for k in KEY_FIELDS), row["tau_pdg"]) for row in taus)
    tau_pairs = sum(n == 1 and tau_event_signs[key, -sign] == 1
                    for (key, sign), n in tau_event_signs.items() if sign > 0)
    summary = {
        "status": "PASS", "campaign_id": manifest["campaign_id"], "sample": manifest["sample"],
        "manifest": str(manifest_path), "manifest_sha256": checksum,
        "interface_receipt_sha256": digest(args.interface_receipt), "source_file_ids": sorted(verification["sources"]),
        "analysis_runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                             "pyarrow": pa.__version__, "matplotlib": matplotlib.__version__},
        "tausfccee_head": subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": digest(__file__), "software": manifest["software"], "detector": manifest["detector"],
        "reconstruction": manifest["reconstruction"],
        "counts": {"events": total_events, "pfos": pfo_count, "zero_pfo_events": len(empty),
                   "selected_truth": truth_count, "terminal_generator_taus": len(taus),
                   "exclusive_response_pairs": len(responses),
                   "reco_mc_relations": sum(row["reco_mc_relations"] for row in events),
                   "tau_events_with_two_opposite_sign_terminal_taus": tau_pairs},
        "pfo_diagnostics": diagnostics,
        "selections": {
            "truth": "selected_truth_v1: generatorStatus=1, p>=1e-10 GeV, no PDG +/-12, +/-14, +/-16",
            "fiducial_cuts": None, "reconstructibility_cut": None,
            "matching": "maintained strict_outcome on exported L assignments; exactly tied representatives are ambiguous",
            "response": "single L_ancestor PFO; positive energies and momenta; equal nonzero charge or neutral PFO PDG=22 for truth photon",
            "taus": "terminal non-simulation generator taus; maintained visible topology with explicit pi0",
            "tau_pfos": "L_ancestor PFOs on selected truth descendants owned by exactly one terminal generator tau",
        },
        "event_distributions": {field: {**quantile_summary(row[field] for row in events),
                                       "mean": float(np.mean([row[field] for row in events]))}
                                for field in (*MULTIPLICITIES, "mc_visible")},
        "zero_pfo_event_keys": empty,
    }
    make_plots(out, manifest["sample"], events, matching, differential, taus, responses)
    write_report(out / "REPORT.md", summary, matching, topology, response)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"PASS: {total_events} events, {pfo_count} PFOs, {len(taus)} terminal generator taus, output {out}", flush=True)


if __name__ == "__main__":
    main()
