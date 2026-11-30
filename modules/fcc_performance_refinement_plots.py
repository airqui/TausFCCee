"""Render the L_ancestor-only Phase 2B catalogue and its selection documentation."""

import math
from collections import defaultdict
from pathlib import Path
import shlex

import numpy as np
from PIL import Image

from modules.fcc_performance_catalogue_plots import (
    CATEGORY_LABEL, CHARGES, CHARGE_LABEL, OUTCOME_COLORS, event_multiplicity,
    heatmap, intervals, layout, no_entries, response_histogram, response_trends,
    save_plot, tau_categories, tau_kaons,
)
from scripts.analysis.run_phase2b_refinement import ORIGIN_GROUPS, SIGNED_LABELS
from modules.fcc_catalogue_v3 import PHOTON_COHORTS

LABELS = {"p_gev": "Momentum [GeV]", "energy_gev": "Energy [GeV]", "pt_gev": r"$p_T$ [GeV]",
          "theta_deg": r"$\theta$ [degrees]", "costheta": r"$\cos\theta$", "phi_rad": r"$\phi$ [rad]"}
RESIDUAL_LABELS = {"momentum_residual": r"$(p_{PFO}-p_{MC})/p_{MC}$",
                   "theta_residual_mrad": r"$\theta_{PFO}-\theta_{MC}$ [mrad]"}
ALL_RESIDUAL_LABELS = {**RESIDUAL_LABELS, "phi_residual_mrad": r"Wrapped $\phi_{PFO}-\phi_{MC}$ [mrad]"}
COLORS = ("#286d78", "#d17818", "#4977ac", "#765b9c", "#149477", "#674c44", "#d55d6f")


def bar(ax, rows, key, ylabel, *, logarithmic=False):
    x = np.arange(len(rows))
    ax.bar(x, [row["count"] for row in rows], color=COLORS[0])
    ax.set_xticks(x, [str(row[key]) for row in rows], rotation=28, ha="right")
    ax.set_ylabel(ylabel)
    if logarithmic:
        ax.set_yscale("symlog", linthresh=1)


def truth_species(sample, tables):
    fig, (ax,) = layout(sample, "Selected visible MC species", width=9, height=4.1)
    bar(ax, tables["truth_abs_species"], "category", "Selected MC particles", logarithmic=True)
    return fig


def pfo_composition(sample, tables):
    fig, axes = layout(sample, "Pandora PFO composition", 1, 2, width=11, height=4.3)
    bar(axes[0], tables["pfo_abs_type"], "category", "PFOs", logarithmic=True)
    axes[0].set_xlabel("Stored PFO type")
    bar(axes[1], tables["pfo_abs_charge"], "category", "PFOs")
    axes[1].set_xlabel("Absolute charge [e]")
    return fig


def photon_label(label, v4):
    if v4 and label == PHOTON_COHORTS[-1]:
        return "Non-tau-linked photons (ISR/beam-like)"
    return label


def plot_spectrum(ax, rows, axis, *, colors=COLORS, v4=False):
    grouped = defaultdict(list)
    for row in rows:
        if row["variable"] == axis:
            grouped[row["group"]].append(row)
    for i, (label, block) in enumerate(grouped.items()):
        n = block[0]["denominator"]
        regular = [row for row in block if type(row["bin"]) is int]
        if not n:
            continue
        ax.stairs([row["count"] / n for row in regular],
                  [regular[0]["low"], *(row["high"] for row in regular)],
                  label=f"{photon_label(label, v4)} ({n:,})", color=colors[i % len(colors)])
    ax.set(xlabel=LABELS[axis], ylabel="Fraction per bin")
    if axis in ("energy_gev", "p_gev", "pt_gev"):
        high = next((row["high"] for row in rows if row["variable"] == axis and row["bin"] == 0), .2)
        ax.set_xscale("symlog", linthresh=high)
    if not ax.has_data():
        no_entries(ax)


def spectra_figure(sample, tables, key, caption, variables, *, v4=False):
    ncols = min(4, len(variables))
    nrows = math.ceil(len(variables) / ncols)
    if len(variables) == 5:
        ncols = 3
    fig, axes = layout(sample, caption, nrows, ncols, width=3.8 * ncols, height=4.3 + 2.8 * (nrows - 1))
    for ax, axis in zip(axes, variables):
        plot_spectrum(ax, tables[key], axis, v4=v4)
    for ax in axes[len(variables):]:
        ax.set_visible(False)
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes if ax.has_data()), ([], []))
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=min(4, len(labels)), fontsize=8, frameon=False)
    return fig


def integrated_matching(sample, tables):
    rows = tables["matching_integrated"]
    fig, (ax,) = layout(sample, "L_ancestor accepted matching by MC species", width=9.4, height=4.3)
    x = np.arange(len(rows))
    intervals(ax, x, rows, color=COLORS[0], label="L_ancestor")
    ax.set_xticks(x, [f"{row['species']}\nN={row['denominator']:,}" for row in rows])
    ax.set(ylabel="Accepted match fraction", ylim=(-.04, 1.08))
    if not ax.has_data():
        no_entries(ax)
    return fig


def plot_matching(ax, rows, variable, label, color):
    if not rows:
        return
    regular = [row for row in rows if row["high"] is not None and math.isfinite(row["high"])]
    n = sum(row["denominator"] for row in rows)
    centers = [(row["low"] + row["high"]) / 2 for row in regular]
    intervals(ax, centers, regular, color=color, label=f"{label} (N={n:,})")
    ax.set(xlabel=f"Truth {LABELS[variable]}", ylabel="Accepted match fraction",
           ylim=(-.04, 1.08), xlim=(regular[0]["low"], regular[-1]["high"]))
    if variable in ("p_gev", "energy_gev"):
        ax.set_xscale("symlog", linthresh=regular[0]["high"])
    return n


def matching_species(sample, tables, variable):
    names = [row["species"] for row in tables["truth_species"]]
    ncols = min(3, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = layout(sample, f"L_ancestor matching vs truth {LABELS[variable]}", nrows, ncols,
                       width=4.05*ncols, height=3.05*nrows)
    for ax, name in zip(axes, names):
        rows = [row for row in tables["matching_differential"] if row["species"] == name and row["variable"] == variable]
        n = plot_matching(ax, rows, variable, name, COLORS[0])
        ax.set_title(f"{name} · N={n:,}")
        if not ax.has_data():
            no_entries(ax, "No selected MC" if not n else "No populated displayed bins")
    for ax in axes[len(names):]:
        ax.set_visible(False)
    return fig


def outcomes(sample, tables):
    rows = tables["truth_match_outcomes"]
    names = [row["species"] for row in tables["truth_species"]]
    fig, (ax,) = layout(sample, "L_ancestor truth outcomes", width=9.8, height=4.5)
    keyed = {(row["species"], row["outcome"]): row for row in rows}
    bottom = np.zeros(len(names))
    for outcome, color in OUTCOME_COLORS.items():
        heights = [keyed[name, outcome]["fraction"] or 0 for name in names]
        ax.bar(np.arange(len(names)), heights, bottom=bottom, color=color, label=outcome)
        bottom += heights
    ax.set_xticks(range(len(names)), [f"{name}\nN={keyed[name, next(iter(OUTCOME_COLORS))]['denominator']:,}" for name in names])
    ax.set(ylabel="Fraction of selected MC", ylim=(0, 1.04))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    return fig


def ancestor_status(sample, tables):
    rows = tables["pfo_link_status"]
    fig, (ax,) = layout(sample, "L_ancestor status across standalone PFOs", width=8.8, height=4.0)
    if rows:
        ax.barh([row["status"].replace("_", " ") for row in rows], [row["numerator"] for row in rows], color=COLORS[0])
        ax.set(xlabel=f"PFOs (N={rows[0]['denominator']:,})", xscale="symlog")
    else:
        no_entries(ax, "No selected PFOs")
    return fig


def type_matrix(sample, tables, *, annotate=False):
    rows = tables["paired_truth_pfo_type"]
    fig, (ax,) = layout(sample, "MC truth species vs stored Pandora PFO type",
                         width=10.9, height=4.9)
    if not rows:
        no_entries(ax, "No selected pairs")
        return fig
    names = list(dict.fromkeys(row["species"] for row in rows))
    types = list(dict.fromkeys(row["pfo_type"] for row in rows))
    indexed = {(row["species"], row["pfo_type"]): row for row in rows}
    values = np.array([[indexed[name, code]["fraction"] for code in types] for name in names], dtype=float)
    ylabels = [f"{name} (N={indexed[name, types[0]]['denominator']:,})" for name in names]
    heatmap(ax, values, types, ylabels, "Fraction per paired MC species", fig, vmax=1)
    if annotate:
        for iy, ix in np.argwhere(values > .10):
            value = values[iy, ix]
            ax.text(ix, iy, f"{value:.1%}", ha="center", va="center", fontsize=8,
                    color="white" if value > .54 else "#152637")
    ax.set(xlabel="Stored Pandora PFO type", ylabel="Selected MC species")
    return fig


def type_composition(sample, tables):
    rows = tables["pfo_type_composition"]
    fig, (ax,) = layout(sample, "L_ancestor composition of each stored PFO type", width=10.1, height=4.8)
    if not rows:
        no_entries(ax, "No selected PFOs")
        return fig
    names = list(dict.fromkeys(row["pfo_type"] for row in rows))
    states = list(dict.fromkeys(row["outcome"] for row in rows))
    indexed = {(row["pfo_type"], row["outcome"]): row for row in rows}
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for color, state in zip(COLORS, states):
        heights = [indexed[name, state]["fraction"] for name in names]
        ax.bar(x, heights, bottom=bottom, label=state, color=color)
        bottom += heights
    ax.set_xticks(x, [f"{name}\nN={indexed[name, states[0]]['denominator']:,}" for name in names],
                  rotation=31, ha="right")
    ax.set(xlabel="Stored Pandora PFO type", ylabel="Fraction within stored type", ylim=(0, 1.03))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    return fig


def tau_multiplicities(sample, tables):
    fields = {"visible_charged": "Stable charged daughters", "pi0_in_topology": "Topology π⁰", "visible_photons": "Stable photons"}
    fig, axes = layout(sample, "Tau multiplicities · daughter and tau cuts applied separately", 1, 3, width=13.5, height=4.4)
    rows = tables["tau_multiplicities"]
    for ax, (field, label) in zip(axes, fields.items(), strict=True):
        for i, charge in enumerate(CHARGES):
            block = [row for row in rows if row["tau_charge_e"] == charge and row["group"] == field]
            n = block[0]["denominator"]
            if n:
                ax.stairs([100 * row["count"] / n for row in block], np.arange(len(block) + 1) - .5,
                          color=COLORS[i], label=f"{CHARGE_LABEL[charge]} ({n:,} taus)")
        ax.set(xlabel=f"{label} per tau", ylabel="Fraction of tau decays [%]")
        if ax.has_data():
            ax.legend(fontsize=8)
        else:
            no_entries(ax)
    return fig


def tau_products(sample, tables):
    detail = tables["tau_visible_products_by_pdg"]
    composition = tables["tau_daughter_species"]
    fig, (ax, matrix) = layout(sample, "Selected stable generator daughters · original terminal tau categories",
                               1, 2, width=14.5, height=5.2)
    pdgs = sorted({row["pdg"] for row in detail}, key=lambda pdg: (abs(pdg), pdg))
    x = np.arange(len(pdgs))
    for charge, offset, color in zip(CHARGES, (-.19, .19), COLORS[:2], strict=True):
        counts = [sum(row["particles"] for row in detail if (row["tau_charge_e"], row["pdg"]) == (charge, pdg))
                  for pdg in pdgs]
        ax.bar(x + offset, counts, width=.36, color=color, label=CHARGE_LABEL[charge])
    ax.set_xticks(x, [SIGNED_LABELS.get(pdg, f"PDG {pdg:+d}") for pdg in pdgs], rotation=35, ha="right")
    ax.set(xlabel="Stable generator daughter", ylabel="Daughters", yscale="symlog")
    ax.legend()
    names = list(dict.fromkeys(row["species"] for row in composition))
    values = {(row["category"], row["species"]): row["mean_per_tau"] for row in composition}
    array = np.array([[values[category, name] for name in names] for category in CATEGORY_LABEL], dtype=float)
    heatmap(matrix, array, names, list(CATEGORY_LABEL.values()), "Mean stable daughters per tau", fig)
    if composition and "annotate" in composition[0]:
        matrix.set_title("Annotations show mean ± SD")
        max_mean = max((row["mean_per_tau"] or 0 for row in composition), default=0)
        for row in composition:
            if row["annotate"]:
                matrix.text(names.index(row["species"]), list(CATEGORY_LABEL).index(row["category"]),
                            f'{row["mean_per_tau"]:.2f} ± {row["std_per_tau"]:.2f}',
                            ha="center", va="center", fontsize=8,
                            color="white" if row["mean_per_tau"] > max_mean*.55 else "#14293c")
    return fig


def truth_origin(sample, tables, matching):
    names = [row["species"] for row in tables["truth_species"]]
    variables = ("p_gev", "costheta", "phi_rad") if "matching_nonaccepted" in tables else ("p_gev", "costheta")
    fig, axes = layout(sample, "L_ancestor matching by tau ancestry" if matching else "Selected MC kinematics by tau ancestry",
                       len(names), len(variables), width=5.1 * len(variables), height=max(4, 2.2 * len(names)))
    for number, name in enumerate(names):
        for index, axis in enumerate(variables):
            ax = axes[len(variables)*number + index]
            labels = ("Tau chain", "Non-tau")
            groups = [f"{name} · {label}" for label in labels]
            if matching:
                for color, key, label in zip(COLORS[:2], groups, labels, strict=True):
                    plot_matching(ax, [r for r in tables["truth_origin_matching"] if r["species"] == key and
                                       r["variable"] == axis], axis, label, color)
            else:
                by_label = dict(zip(groups, labels, strict=True))
                plot_spectrum(ax, [{**r, "group": by_label[r["group"]]} for r in tables["truth_origin_kinematics"]
                                   if r["group"] in by_label], axis)
            ax.set_title(name)
            if ax.has_data():
                ax.legend(loc="best", fontsize=7)
            elif matching:
                no_entries(ax, "No populated bins")
    return fig


def photon_matching(sample, tables, *, coarse=False, v4=False):
    variables = ("p_gev", "energy_gev", "costheta", "phi_rad") if "matching_nonaccepted" in tables else ("p_gev", "energy_gev", "costheta")
    key, groups = ("photon_cohort_matching", PHOTON_COHORTS) if coarse else ("photon_origin_matching", ORIGIN_GROUPS)
    fig, axes = layout(sample, "Photon L_ancestor matching by stored origin", 1, len(variables),
                       width=(13.9 if len(variables) == 3 else 16.0), height=4.6)
    for ax, axis in zip(axes, variables, strict=True):
        for color, label in zip(COLORS, groups):
            rows = [row for row in tables[key] if row["species"] == label and row["variable"] == axis]
            plot_matching(ax, rows, axis, photon_label(label, v4), color)
        if not ax.has_data():
            no_entries(ax, "No populated bins")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 3), fontsize=8, frameon=False)
    return fig


def residual_histogram(sample, tables):
    fig, axes = layout(sample, "Signed residuals of exclusive L_ancestor pairs", 1, 2, width=10.6, height=4.4)
    for ax, (variable, xlabel) in zip(axes, RESIDUAL_LABELS.items(), strict=True):
        groups = defaultdict(list)
        for row in tables["residual_distributions"]:
            if row["variable"] == variable:
                groups[row["species"]].append(row)
        for i, (name, block) in enumerate(groups.items()):
            n = block[0]["denominator"]
            if not n or name == "All selected pairs" or name in PHOTON_COHORTS[1:]:
                continue
            regular = block[1:-1]
            ax.stairs([row["count"] / n for row in regular],
                      [regular[0]["low"], *(row["high"] for row in regular)], label=f"{name} ({n:,})",
                      color=COLORS[i % len(COLORS)])
        ax.set(xlabel=xlabel, ylabel="Fraction of pairs per bin")
        if ax.has_data():
            ax.set_yscale("log")
        else:
            no_entries(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=min(4, len(labels)), frameon=False, fontsize=8)
    return fig


def residual_trend(sample, tables):
    fig, axes = layout(sample, "Exclusive L_ancestor residuals · median and central 68% halfwidth",
                       2, 3, width=13.5, height=6.6)
    rows = tables["residual_trends"]
    for i, (residual, ylabel) in enumerate(RESIDUAL_LABELS.items()):
        for j, (axis, field) in enumerate((("p_gev", "median"), ("costheta", "median"), ("costheta", "central68_halfwidth"))):
            ax = axes[3*i+j]
            names = list(dict.fromkeys(row["species"] for row in rows
                                      if row["species"] not in ("All selected pairs", *PHOTON_COHORTS[1:])))
            for index, name in enumerate(names):
                block = [row for row in rows if (row["species"], row["residual"], row["axis"]) == (name, residual, axis)
                         and math.isfinite(row["high"])]
                if any(row[field] is not None for row in block):
                    ax.plot([(row["low"] + row["high"])/2 for row in block],
                            np.array([row[field] for row in block], dtype=float),
                            "o-", markersize=3, color=COLORS[index % len(COLORS)], label=name)
            ax.set(xlabel=f"Truth {LABELS[axis]}", ylabel=f"{'Median' if field == 'median' else '68% halfwidth'} {ylabel}")
            if axis == "p_gev":
                ax.set_xscale("symlog", linthresh=rows[0]["high"])
            if not ax.has_data():
                no_entries(ax, "No bins meet minimum population")
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes if ax.has_data()), ([], []))
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=min(5, len(labels)), frameon=False)
    return fig


# IDs link the revised catalogue to Phase 2B. Each entry names its numerical tables.
PLOTS = (
    ("A1", "truth_species", "Modified Phase 2B", truth_species, "Readable charge-combined MC species", "Particle count",
     "Selected MC particles, using truth kinematics. Every observed absolute PDG is retained.", "truth_abs_species"),
    ("A2/B1/B2", "event_multiplicities", "Retained Phase 2B", event_multiplicity, "MC or PFO multiplicity per event", "Event count",
     "All event keys. MC and PFO cuts use each object's own kinematics. Zero bins remain.", "event_multiplicities"),
    ("A3/A4", "truth_kinematics", "Retained Phase 2B",
     lambda s, t: spectra_figure(s, t, "truth_kinematics", "Selected MC kinematics", ("p_gev", "energy_gev", "costheta")),
     "Truth p, E [GeV] and cos(θ)", "Fraction of selected MC per species per bin",
     "Selected MC in the given species.", "truth_kinematics"),
    ("B3", "pfo_charge_and_type", "Modified Phase 2B", pfo_composition, "Stored PFO type and absolute charge [e]", "PFO count",
     "Standalone Pandora PFOs selected by reconstructed kinematics. Absolute PDG groups only.", "pfo_abs_type, pfo_abs_charge"),
    ("B4", "pfo_kinematics", "Retained Phase 2B",
     lambda s, t: spectra_figure(s, t, "pfo_kinematics", "Pandora PFO kinematics", ("p_gev", "energy_gev", "costheta")),
     "Reconstructed p, E [GeV] and cos(θ)", "Fraction within all, charged or neutral PFOs per bin",
     "Standalone Pandora PFOs selected by reconstructed kinematics. Undefined angles are counted separately.", "pfo_kinematics"),
    ("C1", "matching_integrated", "Modified Phase 2B", integrated_matching, "Charge-combined truth species", "Accepted fraction, Wilson 68.27%",
     "L_ancestor ranked representative, using all selected truth in each species.", "matching_integrated"),
    ("C2a", "matching_vs_momentum", "Modified Phase 2B", lambda s, t: matching_species(s, t, "p_gev"),
     "Truth p [GeV]", "Accepted fraction, Wilson 68.27%", "Selected truth per bin and species. L_ancestor ranked representative.", "matching_differential"),
    ("C2b", "matching_vs_energy", "Modified Phase 2B", lambda s, t: matching_species(s, t, "energy_gev"),
     "Truth E [GeV]", "Accepted fraction, Wilson 68.27%", "Selected truth per bin and species. L_ancestor ranked representative.", "matching_differential"),
    ("C3", "matching_vs_costheta", "Modified Phase 2B", lambda s, t: matching_species(s, t, "costheta"),
     "Truth cos(θ)", "Accepted fraction, Wilson 68.27%", "Selected truth per bin and species. L_ancestor ranked representative.", "matching_differential"),
    ("C5a", "truth_match_outcomes", "Modified Phase 2B", outcomes, "Selected MC species", "Fraction of selected MC",
     "L_ancestor distinguishes a single PFO, a ranked representative from several, an exact tie and no assigned PFO.", "truth_match_outcomes"),
    ("C5b", "pfo_link_diagnostics", "Modified Phase 2B", ancestor_status, "PFO count by L_ancestor status", "Assignment status",
     "Standalone PFOs with the reconstructed-side selection.", "pfo_link_status"),
    ("C6/C7", "exclusive_pfo_response", "Retained Phase 2B", response_histogram, "Charged p(PFO)/p(MC), photon E(PFO)/E(MC)", "Fraction per selected-pair bin",
     "Truth-side cut, singleton L_ancestor, same charged sign/value or neutral PFO type 22 for photons. Positive finite kinematics.", "exclusive_response_distributions"),
    ("C8", "exclusive_response_trends", "Retained Phase 2B", response_trends, "Truth charged p [GeV], photon E [GeV], and cos(θ)", "Median ratio and q16–q84",
     "Same exclusive pair cohort as C6/C7. Population threshold is in CONFIG.yaml.", "exclusive_response_trends"),
    ("D1/D6", "tau_decay_categories", "Retained Phase 2B", tau_categories, "Fraction of terminal tau decays by charge", "Original exclusive category",
     "Terminal generator tau selected by tau kinematics. Categories are assigned before cuts.", "tau_categories"),
    ("D2/D3", "tau_visible_multiplicities", "Modified Phase 2B", tau_multiplicities, "Selected daughter counts and topology π⁰ per tau", "Fraction of tau decays [%]",
     "Charged and photon panels use daughter kinematics and all parent terminal taus. The π⁰ panel selects the terminal tau and keeps its full topology.", "tau_multiplicities"),
    ("D4/D7", "tau_visible_products", "Modified Phase 2B", tau_products, "Signed daughter species or stable product class", "Count by parent charge or mean per tau in the original category",
     "Selected stable daughters with unique terminal tau ownership, keeping all parent taus in the class denominator. π⁰ is represented in the separate topology plot.", "tau_visible_products_by_pdg, tau_daughter_species"),
    ("D5", "tau_kaon_presence", "Retained Phase 2B", tau_kaons, "K presence anywhere in the stored terminal tree", "Fraction within tau charge",
     "Terminal taus selected by tau kinematics. Charged K and neutral K flags may overlap.", "tau_kaons"),
    ("E1/E2", "truth_vs_pfo_type", "Modified Phase 2B", type_matrix, "Named absolute Pandora PFO type", "MC species, row normalized",
     "Truth-selected MC with one L_ancestor PFO. All stored type codes in the population are available to the matrix.", "paired_truth_pfo_type"),
    ("T1", "terminal_tau_kinematics", "Recovered talk2",
     lambda s, t: spectra_figure(s, t, "terminal_tau_kinematics", "Terminal generator tau kinematics", ("p_gev", "pt_gev", "theta_deg", "costheta")),
     "Tau p and pT [GeV], θ [degrees] and cos(θ)", "Fraction of selected terminal taus per bin",
     "Tau-side selection applied to terminal generator taus of either charge.", "terminal_tau_kinematics"),
    ("T2", "tau_daughter_kinematics", "Recovered talk2",
     lambda s, t: spectra_figure(s, t, "daughter_kinematics", "Stable selected terminal-tau daughter kinematics", ("p_gev", "pt_gev", "theta_deg", "costheta")),
     "Daughter p and pT [GeV], θ [degrees] and cos(θ)", "Fraction of selected daughters per species per bin",
     "Particle-side selection on stable daughters owned by exactly one terminal tau, independent of the parent cut.", "daughter_kinematics"),
    ("T3", "truth_kinematics_by_tau_origin", "Recovered talk2", lambda s, t: truth_origin(s, t, False),
     "Truth p [GeV] and cos(θ)", "Fraction per bin within each species and ancestry",
     "Selected truth with or without any stored tau ancestor, including earlier tau copies.", "truth_origin_kinematics"),
    ("T4", "matching_by_tau_origin", "Recovered talk2", lambda s, t: truth_origin(s, t, True),
     "Truth p [GeV] and cos(θ)", "L_ancestor accepted fraction, Wilson 68.27%",
     "Truth-selected MC by species, ancestry and bin. Earlier tau copies count for the ancestry split.", "truth_origin_matching"),
    ("T5", "exclusive_signed_residuals", "Recovered talk1/talk2", residual_histogram,
     "Relative momentum residual and signed Δθ [mrad]", "Fraction of pairs per displayed bin and species",
     "Truth-selected singleton pairs with Phase 2B response selections. Tails remain in the table and denominator.", "residual_distributions, residual_summary"),
    ("T6", "exclusive_residual_trends", "Recovered talk1/talk2", residual_trend,
     "Truth p [GeV] or cos(θ)", "Residual median or central 68% halfwidth, relative p or mrad",
     "Same exclusive response pairs as T5. Sparse bins retain counts with undefined estimators.", "residual_trends"),
    ("P1", "photon_kinematics_by_origin", "Recovered talk2",
     lambda s, t: spectra_figure(s, t, "photon_origin_kinematics", "Photon kinematics by stored origin", ("energy_gev", "p_gev", "pt_gev", "costheta")),
     "Photon E, p, pT [GeV] and cos(θ)", "Fraction per bin within each origin group",
     "Selected truth photons. The inclusive overlay contains all exclusive groups.", "photon_origin_kinematics, photon_origins"),
    ("P2", "photon_matching_by_origin", "Recovered talk2", photon_matching,
     "Truth photon p, E [GeV] and cos(θ)", "Accepted fraction, Wilson 68.27%",
     "All selected truth photons in each bin and origin group. L_ancestor ranking. The inclusive series is an overlay.", "photon_origin_matching"),
    ("E3", "pfo_type_ancestor_composition", "New plot", type_composition,
     "Named stored Pandora type", "Fraction within that type",
     "Standalone selected PFOs. Categories are the same absolute MC PDG, a different selected MC PDG, or unresolved L_ancestor.", "pfo_type_composition"),
)


def nonaccepted_matching(sample, tables):
    rows = tables["matching_nonaccepted"]
    fig, (ax,) = layout(sample, "L_ancestor association outcomes by MC species", width=9.6, height=4.5)
    positions = np.arange(len(rows))
    intervals(ax, positions, rows, color=COLORS[0], label="Wilson 68.27%")
    ax.set_xticks(positions, [f"{row['species']}\nN={row['denominator']:,}" for row in rows])
    ax.set(ylabel="Non-accepted association fraction", ylim=(0, 1.12))
    ax.set_yscale("symlog", linthresh=.002)
    if not ax.has_data():
        no_entries(ax)
    return fig


def pfo_diagnostic(sample, tables):
    fig = pfo_composition(sample, tables)
    fig.suptitle(f"{sample} · Pandora PFO types and charges", fontsize=13, fontweight="bold")
    return fig


def overlapping_kaons(sample, tables):
    fig = tau_kaons(sample, tables)
    fig.suptitle(f"{sample} · Generator kaon flags (overlapping)", fontsize=13, fontweight="bold")
    fig.axes[0].set_xticks(range(3), ["Contains K±", "Contains neutral K", "Contains any K"])
    return fig


def exclusive_kaons(sample, tables):
    rows = tables["tau_kaons_exclusive"]
    labels = list(dict.fromkeys(row["category"] for row in rows))
    fig, (ax,) = layout(sample, "Kaon presence in the terminal tau tree · exclusive categories", width=9.4, height=4.6)
    pos = np.arange(len(labels))
    for charge, offset, color in zip(CHARGES, (-.15, .15), COLORS[:2], strict=True):
        block = [row for row in rows if row["tau_charge_e"] == charge]
        intervals(ax, pos + offset, block, color=color, label=f"{CHARGE_LABEL[charge]} (N={block[0]['denominator']:,})")
    ax.set_xticks(pos, labels, rotation=12, ha="right")
    ax.set(ylabel="Fraction within tau charge", ylim=(0, 1.08))
    if ax.has_data():
        ax.legend()
    return fig


def pandora_matrix(sample, tables, *, purity):
    if purity:
        title = "Pandora-type purity · normalized within each stored PFO type"
        rows = tables["pandora_type_purity"]
        truth_key, reco_key, color = "associated_truth", "pandora_type", "% of selected PFOs in column"
    else:
        title = "Pandora-type efficiency · normalized within each selected MC species"
        rows = tables["pandora_type_efficiency"]
        truth_key, reco_key, color = "truth_species", "pandora_outcome", "% of selected MC in row"
    names = list(dict.fromkeys(row[truth_key] for row in rows))
    codes = list(dict.fromkeys(row[reco_key] for row in rows))
    indexed = {(row[truth_key], row[reco_key]): row for row in rows}
    values = np.array([[indexed[name, code]["percent"] for code in codes] for name in names], dtype=float)
    fig, (ax,) = layout(sample, title, width=12, height=6.4)
    xlabels = [f"{code}\nN={indexed[names[0], code]['denominator']:,}" if purity else code for code in codes]
    ylabels = [name if purity else f"{name} (N={indexed[name, codes[0]]['denominator']:,})" for name in names]
    heatmap(ax, values, xlabels, ylabels, color, fig, vmax=100)
    ax.set(xlabel="Stored Pandora type" if purity else "Stored Pandora type or association outcome",
           ylabel="Associated MC species or ancestry outcome" if purity else "Selected MC species")
    for iy in range(len(names)):
        for ix in range(len(codes)):
            value = values[iy, ix]
            if math.isnan(value):
                label = "N/A"
            elif value:
                label = f"{value:.1f}" if value >= 0.1 else "<0.1"
            else:
                label = "0"
            ax.text(ix, iy, label, ha="center", va="center", fontsize=8,
                    color="white" if value > 54 else "#152637")
    return fig


def photon_response(sample, tables, *, v4=False):
    fig, (ax,) = layout(sample, "Exclusive photon-PFO energy response by truth ancestry", width=9.6, height=4.8)
    for color, cohort in zip(COLORS, PHOTON_COHORTS):
        rows = [row for row in tables["photon_cohort_response"] if row["group"] == cohort]
        n = rows[0]["denominator"]
        if n:
            regular = rows[1:-1]
            outside = rows[0]["count"] + rows[-1]["count"]
            ax.stairs([row["count"] / n for row in regular], [regular[0]["low"], *(r["high"] for r in regular)],
                      color=color, label=f"{photon_label(cohort, v4)} (N={n:,}, {outside:,} outside view)")
    ax.set(xlabel="Photon PFO energy / MC energy", ylabel="Fraction of selected pairs per bin")
    if ax.has_data():
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    else:
        no_entries(ax)
    return fig


def azimuth_trends(sample, tables, *, phi_residual=False):
    if phi_residual:
        slots = [("phi_residual_mrad", variable, field) for field in ("median", "central68_halfwidth")
                 for variable in ("p_gev", "costheta")]
        nrows, caption = 2, "Signed azimuth residual vs truth momentum and polar angle"
    else:
        slots = [(metric, "phi_rad", field) for metric in ALL_RESIDUAL_LABELS
                 for field in ("median", "central68_halfwidth")]
        nrows, caption = 3, "Exclusive residual medians and widths vs truth azimuth"
    fig, axes = layout(sample, caption, nrows, 2, width=11.7, height=2.75*nrows + .8)
    species = [row["species"] for row in tables["truth_species"]]
    for ax, (residual, variable, field) in zip(axes, slots, strict=True):
        for idx, name in enumerate(species):
            block = [r for r in tables["residual_trends"] if (r["species"], r["residual"], r["axis"]) ==
                     (name, residual, variable) and r["high"] is not None and math.isfinite(r["high"])]
            if any(r[field] is not None for r in block):
                ax.plot([(r["low"] + r["high"])/2 for r in block], np.array([r[field] for r in block], dtype=float),
                        "o-", markersize=3, color=COLORS[idx % len(COLORS)], label=name)
        stat = "Median" if field == "median" else "68% halfwidth"
        ax.set(xlabel=f"Truth {LABELS[variable]}", ylabel=f"{stat} {ALL_RESIDUAL_LABELS[residual]}")
        if variable == "p_gev" and block:
            ax.set_xscale("symlog", linthresh=block[0]["high"])
        if variable == "phi_rad":
            ax.set_xlim(-math.pi, math.pi)
        if not ax.has_data():
            no_entries(ax, "No bins meet minimum population")
    handles, labels = next(((ax.get_legend_handles_labels()) for ax in axes if ax.has_data()), ([], []))
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=min(5, len(labels)), frameon=False)
    return fig


def single_residual(sample, tables, summary, *, v4=False):
    name, variable, n = summary["species"], summary["variable"], summary["N"]
    label = "All photons" if name == "Photon" else photon_label(name, v4)
    rows = [row for row in tables["residual_distributions"] if (row["species"], row["variable"]) == (name, variable)]
    fig, (ax,) = layout(sample, f"{label} · exclusive L_ancestor pairs", width=7.7, height=4.6)
    block = rows[1:-1]
    ax.set(xlabel=ALL_RESIDUAL_LABELS[variable], ylabel="Fraction of pairs per bin")
    if n:
        ax.stairs([row["count"]/n for row in block], [block[0]["low"], *(row["high"] for row in block)], color=COLORS[0])
        ax.set_yscale("log")
        ax.axvline(summary["median"], color=COLORS[1], linewidth=1.1)
        text = (f"N = {n:,}\nMedian = {summary['median']:.4g}\n"
                f"q16 = {summary['q16']:.4g}   q84 = {summary['q84']:.4g}\n"
                f"Central 68% halfwidth = {summary['central68_halfwidth']:.4g}\n"
                f"Outside display = {summary['underflow'] + summary['overflow']:,}")
    else:
        text = "N = 0\nQuantiles unavailable"
    if summary["undefined_residual"]:
        text += f"\nUndefined residual = {summary['undefined_residual']:,}"
    ax.text(.025, .965, text, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "#c3d0d4", "alpha": .94})
    return fig


V3_OVERRIDES = {
    "pfo_charge_and_type": (pfo_diagnostic, None, None, None),
    "matching_integrated": (nonaccepted_matching, None, "Non-accepted association fraction, Wilson 68.27%", "matching_nonaccepted, matching_integrated"),
    "truth_kinematics": (lambda s, t: spectra_figure(s, t, "truth_kinematics", "Selected MC kinematics", ("p_gev", "energy_gev", "costheta", "phi_rad")),
                         "Truth p, E [GeV], cos(θ) and φ [rad]", None, None),
    "pfo_kinematics": (lambda s, t: spectra_figure(s, t, "pfo_kinematics", "Pandora PFO kinematics", ("p_gev", "energy_gev", "costheta", "phi_rad")),
                       "Reconstructed p, E [GeV], cos(θ) and φ [rad]", None, None),
    "terminal_tau_kinematics": (lambda s, t: spectra_figure(s, t, "terminal_tau_kinematics", "Undecayed tau kinematics (before decay)",
                                 ("p_gev", "pt_gev", "theta_deg", "costheta", "phi_rad")),
                                 "Tau p and pT [GeV], θ [degrees], cos(θ) and φ [rad]", None, None),
    "tau_daughter_kinematics": (lambda s, t: spectra_figure(s, t, "daughter_kinematics", "Stable selected tau daughter kinematics",
                                ("p_gev", "pt_gev", "theta_deg", "costheta", "phi_rad")),
                                "Daughter p and pT [GeV], θ [degrees], cos(θ) and φ [rad]", None, None),
    "truth_kinematics_by_tau_origin": (None, "Truth p [GeV], cos(θ) and φ [rad]", None, None),
    "matching_by_tau_origin": (None, "Truth p [GeV], cos(θ) and φ [rad]", None, None),
    "photon_kinematics_by_origin": (lambda s, t: spectra_figure(s, t, "photon_origin_kinematics", "Photon kinematics by stored origin",
                                    ("energy_gev", "p_gev", "pt_gev", "costheta", "phi_rad")),
                                    "Photon E, p, pT [GeV], cos(θ) and φ [rad]", None, None),
    "photon_matching_by_origin": (None, "Truth photon p, E [GeV], cos(θ) and φ [rad]", None, None),
    "tau_kaon_presence": (overlapping_kaons, None, None, None),
    "tau_visible_products": (None, None, "Daughter counts and mean per original-category tau. Annotations show mean ± SD", None),
}
V3_PLOTS = (
    ("C10", "matching_vs_phi", "Phase 2B v3", lambda s, t: matching_species(s, t, "phi_rad"),
     "Truth φ [rad]", "L_ancestor accepted fraction, Wilson 68.27%", "Selected truth per species and bin. Undefined azimuth rows remain in the table.", "matching_differential"),
    ("D9", "tau_kaon_presence_exclusive", "Phase 2B v3", exclusive_kaons,
     "Exclusive charged and neutral kaon combinations", "Fraction within terminal tau charge",
     "Stored terminal generator decay tree. Tau-side cuts in the fiducial variant.", "tau_kaons_exclusive"),
    ("E5", "pandora_type_efficiency", "Phase 2B v3", lambda s, t: pandora_matrix(s, t, purity=False),
     "Stored type or association outcome", "Selected MC species with row-normalized percentages",
     "All selected MC by true species. One type outcome for singleton L_ancestor links. Multiple, ambiguous and no association are separate outcomes.", "pandora_type_efficiency, pandora_type_metrics"),
    ("E6", "pandora_type_purity", "Phase 2B v3", lambda s, t: pandora_matrix(s, t, purity=True),
     "Stored Pandora type", "Associated MC species or ancestry outcome with column-normalized percentages",
     "All selected PFOs of each stored type. Selection is on reconstructed kinematics. Empty types have N/A purity.", "pandora_type_purity, pandora_type_metrics"),
    ("P3", "photon_cohort_kinematics", "Phase 2B v3", lambda s, t: spectra_figure(s, t, "photon_cohort_kinematics",
     "Photon kinematics by tau ancestry", ("p_gev", "energy_gev", "pt_gev", "costheta", "phi_rad")),
     "Truth photon p, E, pT [GeV], cos(θ) and φ [rad]", "Fraction per bin within each truth cohort",
     "All selected photons or the exclusive tau-linked and non-tau-linked populations. The all-photon series is an overlay.", "photon_cohort_kinematics"),
    ("P4", "photon_cohort_matching", "Phase 2B v3", lambda s, t: photon_matching(s, t, coarse=True),
     "Truth photon p, E [GeV], cos(θ) and φ [rad]", "Accepted L_ancestor match fraction, Wilson 68.27%",
     "Truth-selected photons in each bin. The all-photon curve contains both exclusive ancestry cohorts.", "photon_cohort_matching"),
    ("P5", "photon_cohort_response", "Phase 2B v3", photon_response, "Photon PFO energy / MC photon energy",
     "Fraction of selected pairs per bin", "Exclusive photon PFO pairs, with truth-side cuts and stored truth ancestry.", "photon_cohort_response"),
    ("C11", "residual_trends_vs_phi", "Phase 2B v3", azimuth_trends,
     "Truth φ [rad]", "Median and central 68% halfwidth of each residual",
     "Exclusive L_ancestor response pairs. Per-bin counts, undefined azimuth and sparse bins are retained in the tables.", "residual_trends"),
    ("C12", "phi_residual_trends", "Phase 2B v3", lambda s, t: azimuth_trends(s, t, phi_residual=True),
     "Truth p [GeV] and cos(θ)", "Median and central 68% halfwidth of signed Δφ [mrad]",
     "Exclusive response pairs with defined truth and PFO azimuth and the configured minimum entries per displayed bin.", "residual_trends"),
)


def plot_specs(extended, v4=False):
    for id_, filename, history, render, x, y, scope, tables in PLOTS:
        if extended and filename in V3_OVERRIDES:
            updated, xlabel, ylabel, tab = V3_OVERRIDES[filename]
            yield id_, filename, "Extended in v3", updated or render, xlabel or x, ylabel or y, scope, tab or tables
        elif v4 and filename == "truth_vs_pfo_type":
            yield id_, filename, "Annotated in v4", lambda s, t: type_matrix(s, t, annotate=True), x, y, (
                scope + " Cells strictly above 10% show percentages."
            ), tables
        else:
            yield id_, filename, history, render, x, y, scope, tables
    if extended:
        for id_, filename, history, render, x, y, scope, tables in V3_PLOTS:
            if v4 and id_ == "P3":
                render = lambda s, t: spectra_figure(s, t, "photon_cohort_kinematics", "Photon kinematics by origin",
                                                     ("p_gev", "energy_gev", "pt_gev", "costheta", "phi_rad"), v4=True)
                y = "Fraction per bin within each photon origin"
            if v4 and id_ == "P4":
                render = lambda s, t: photon_matching(s, t, coarse=True, v4=True)
                scope = "Truth-selected photons in each bin. The all-photon series overlays both origin groups."
            if v4 and id_ == "P5":
                render = lambda s, t: photon_response(s, t, v4=True)
            yield id_, filename, history, render, x, y, scope, tables


def residual_path(name, variable):
    folder = {
        "Tau-linked photons": "photon/tau_linked", "Non-tau-linked photons": "photon/non_tau_linked",
    }.get(name, name.lower().replace(" ", "_"))
    return f"residuals/{folder}/{variable}.png"


def v3_report(validation, selections, *, v4=False):
    lines = [
        "", "## Azimuth, residuals and tau products", "",
        "Azimuth uses [−π, π) in radians. The positive π boundary enters the negative π bin. "
        "A zero transverse momentum has undefined azimuth. These rows remain in integrated populations and "
        "are counted separately in the azimuth spectra and matching CSVs. Δφ is "
        "atan2(sin(φ_PFO − φ_MC), cos(φ_PFO − φ_MC)) in mrad and requires both azimuths. "
        "The standalone residual figures report N, median, q16, q84 and (q84 − q16)/2 from all defined residuals, "
        "including underflow and overflow. The combined signed Δp/p and Δθ figures and trends are retained.", "",
        ("All-photon plots overlay Tau-linked photons and Non-tau-linked photons (ISR/beam-like). " if v4 else
         "All-photon results overlay tau-linked and non-tau-linked cohorts defined by stored tau ancestry. ") +
        "photon_origin_v1 retains positive ISR evidence and unresolved labels separately. Unresolved PFOs receive "
        "no truth origin. The undecayed tau label refers to the last generator-level tau copy immediately before decay.", "",
        "The Contains K±, Contains neutral K and Contains any K flags overlap. The exclusive summary partitions "
        "the selected terminal tau population. Both read the stored decay tree. The daughter heatmap uses per-tau counts "
        "in the original category, including zero passing daughters. Its empirical variance uses denominator N. "
        "Cells show mean ± standard deviation when the mean or the mean plus one standard deviation reaches one.", "",
        "## Pandora-type efficiency and purity", "",
        "All type assignments use the absolute stored Pandora PFO PDG. The efficiency denominator is all selected MC particles "
        "of the row species. Each truth particle contributes once. A singleton L_ancestor association contributes its stored type. "
        "A ranked multiple-PFO case, an exact tie, or an unmatched particle contributes to its own outcome column. "
        "Unmatched truth rows record absence of an accepted association under this definition.", "",
        "The purity denominator is all selected PFOs of each stored type. Each PFO contributes its L_ancestor target species "
        "or an explicit ambiguous or unresolved ancestry outcome. Resolved truth of every species contributes, including targets "
        "outside the truth-side fiducial acceptance. Several PFOs may share a truth ancestor because the denominator counts PFOs. "
        "Efficiency uses the truth-side cut and purity uses the PFO-side cut.", "",
        "The metrics CSV separates the ranked accepted-association fraction, singleton coverage, same-type singleton efficiency "
        "over all selected truth, the same-type fraction conditional on a singleton, and same-type purity. The separate conditional "
        "type matrix normalizes over singleton-paired truth. CSVs give counts, denominators, percentages and undefined cells. "
        "The integrated matching plot shows 1 − f_match with reflected Wilson bounds. The accepted fraction table remains available.", "",
        "| Selection | Selected true charged kaons | Pandora charged-kaon PFOs | True charged-kaon efficiency-row outcomes |",
        "| --- | ---: | ---: | --- |",
    ]
    for slug, _, caption in selections:
        row = validation["selections"][slug]["v3_checks"]
        outcomes = ", ".join(f"{name} {count:,}" for name, count in row["truth_charged_kaon_outcomes"].items() if count)
        lines.append(f"| {caption.replace('|cos θ|', 'abs(cos θ)')} | {row['truth_charged_kaons']:,} | "
                     f"{row['pandora_assigned_charged_kaons']:,} | {outcomes or 'No selected truth'} |")
    if not validation["selections"]["inclusive"]["v3_checks"]["pandora_assigned_charged_kaons"]:
        lines += ["", "The stored Pandora population contains no charged kaons. The mandatory reconstructed charged-kaon "
                  "efficiency column records zero entries. Its purity column is N/A. True charged kaons remain a separate "
                  "MC species in both matrices.", ""]
    return lines


def render_refinement(out, sample, selection, tables, *, extended=False, v4=False):
    out.mkdir()
    figures = {}
    sample_label = f"{sample} · {selection}"

    def publish(fig, relative, id_, **details):
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        save_plot(fig, path.parent, path.name)
        with Image.open(path) as image:
            pixels = list(image.size)
            image.verify()
        figures[relative] = {"id": id_, "size_px": pixels, **details}

    for id_, filename, _, render, *_ in plot_specs(extended, v4):
        publish(render(sample_label, tables), f"{filename}.png", id_)
    if extended:
        for summary in tables["residual_summary"]:
            name, variable = summary["species"], summary["variable"]
            if name == "All selected pairs" or not summary["eligible_pairs"]:
                continue
            label = "All photons" if name == "Photon" else photon_label(name, v4)
            publish(single_residual(sample_label, tables, summary, v4=v4), residual_path(name, variable),
                    f"R-{name.lower().replace(' ', '-')}-{variable}", species=label, variable=variable,
                    pairs=summary["N"])
    return figures


def write_documents(out, provenance, validation, selections, *, extended=False, v4=False):
    title = "Phase 2B_v4" if v4 else "Phase 2B refinement"
    catalogue = [
        f"# {title} plot catalogue", "",
        "MC and PFO figures use the validated V2 REC. Association quantities use the exported L_ancestor "
        "assignments and the maintained TausFCCee truth-to-PFO ranking. Tau and photon origins use stored MC genealogy. "
        "The selections and exact populations are recorded in `OUTPUT_VALIDATION.json`.", "",
    ]
    if v4:
        bins = validation["angular_bins"]
        angular_note = (
            f"The angular edges in CONFIG.yaml give {bins['costheta']} cos(θ) bins and {bins['phi_rad']} φ bins. "
            "The inclusive non-tau-linked photon accumulation near φ = 0 is displayed as recorded. "
            "Very small transverse momenta can make φ sensitive to the generator convention."
        )
        catalogue.extend([angular_note, ""])
    catalogue += [
        "| ID | History | X variable | Y variable and normalization | Object selection and denominator | Table | Inclusive | Fiducial |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    gallery = [f"# {title} plot gallery", "", "[Catalogue](PLOT_CATALOG.md) · [Report](REPORT.md) · [Reproduce](REPRODUCE.md)", ""]
    for slug, _, caption in selections:
        gallery += [f"- [{caption}](#{slug})"]
    gallery += [""]
    for id_, filename, history, _, x, y, scope, tables in plot_specs(extended, v4):
        paths = [f"[Figure](plots/{slug}/{filename}.png)" for slug, _, _ in selections]
        source_tables = ", ".join(
            f"[{table.replace('photon_cohort_', 'Grouped photon origin ') if v4 else table}](tables/inclusive/{table}.csv)"
            for table in tables.split(", ")
        )
        catalogue.append(f"| {id_} | {history} | {x} | {y} | {scope} | {source_tables} | {' | '.join(paths)} |".replace("|cos θ|", "abs(cos θ)"))
    if extended:
        residuals = {}
        for slug, _, _ in selections:
            for path, entry in validation["selections"][slug]["figures"].items():
                if path.startswith("residuals/"):
                    residuals[path] = entry
        for path, entry in residuals.items():
            paths = [f"[Figure](plots/{slug}/{path})" if path in validation["selections"][slug]["figures"]
                     else ("No entries" if v4 else "Empty cohort") for slug, _, _ in selections]
            x = {"momentum_residual": "(p_PFO − p_MC)/p_MC", "theta_residual_mrad": "Signed Δθ [mrad]",
                 "phi_residual_mrad": "Wrapped signed Δφ [mrad]"}[entry["variable"]]
            catalogue.append(f"| {entry['id']} | Phase 2B v3 | {x} | Fraction per bin | {entry['species']}, exclusive truth-selected pairs with a defined residual | "
                             f"[Summary](tables/inclusive/residual_summary.csv) | {' | '.join(paths)} |")
    if not extended:
        catalogue.append("| E4 | Deferred | Calibrated PID | — | Requires per-PFO algorithm tags, hypotheses, calibration and linked detector measurements. | — | — | — |")
    catalogue += [
        "| C9 | Deferred | Neutral-hadron response | — | Requires a validated neutral-hadron pairing and energy selection. | — | — | — |",
        "| D8 | Deferred | Reconstructed tau candidates | — | Requires keyed tau candidates, constituent PFO IDs, and a truth-to-candidate contract. | — | — | — |",
        "", "The table links point to the inclusive CSVs. The same names are available under each configured selection directory. "
        "Empty bins have populations and undefined fractions. Unplotted tails remain in the CSVs.", "",
    ]
    for slug, _, caption in selections:
        gallery += [f'<a id="{slug}"></a>', "", f"## {caption}", "",
                    f"[Numerical tables](tables/{slug}/)", "",
                    "| ID | Plot | Selection and denominator |", "| --- | --- | --- |"]
        for id_, filename, _, _, x, _, scope, _ in plot_specs(extended, v4):
            gallery.append(f"| {id_} | [{x}](plots/{slug}/{filename}.png) | {scope} |")
        gallery += [""]
        if extended:
            label = "Truth species or photon origin" if v4 else "Truth cohort"
            gallery += ["### Standalone residuals", "", f"| {label} | Relative momentum | Δθ | Wrapped Δφ |",
                        "| --- | --- | --- | --- |"]
            groups = defaultdict(dict)
            for path, entry in validation["selections"][slug]["figures"].items():
                if path.startswith("residuals/"):
                    groups[entry["species"]][entry["variable"]] = (path, entry["pairs"])
            for name, items in groups.items():
                cells = []
                for metric in ALL_RESIDUAL_LABELS:
                    path, count = items[metric]
                    cells.append(f"[N={count:,}](plots/{slug}/{path})")
                gallery.append(f"| {name} | {' | '.join(cells)} |")
            gallery += [""]
    (out / "PLOT_CATALOG.md").write_text("\n".join(catalogue))
    (out / "PLOT_GALLERY.md").write_text("\n".join(gallery))

    report = [
        f"# {title}", "",
        "This catalogue exercises the analysis framework on the validated V2 campaign. "
        "Each selection uses L_ancestor alone. The original Phase 2B publication is retained separately.", "",
        "[Plot catalogue](PLOT_CATALOG.md) · [Plot gallery](PLOT_GALLERY.md) · [Validation](OUTPUT_VALIDATION.json)", "",
        "## Scope and populations", "",
        "| Selection | Events | Standalone PFOs | Selected MC | Terminal taus | Stable daughters | Response pairs | Type pairs | Figures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for slug, _, caption in selections:
        row = validation["selections"][slug]
        columns = ("events", "standalone_pfos", "truth_particles", "terminal_taus", "stable_tau_daughters",
                   "response_pairs", "type_pairs")
        report.append(f"| {caption.replace('|cos θ|', 'abs(cos θ)')} | " +
                      " | ".join(f"{row[field]:,}" for field in columns) + f" | {len(row['figures'])} |")
    report += [
        "", f"The underlying data retain {len(validation['unfiltered']['zero_pfo_event_keys'])} zero-PFO event keys and "
        "the original string source IDs. Fiducial event multiplicity keeps every event. PFO spectra and composition select "
        "reconstructed p and angle, while matching, response and the paired type matrix apply only the truth cut. "
        "There is no PFO-side acceptance cut on those pairs.", "",
        "Terminal tau categories and kaon flags use the terminal tau's momentum and angle in the fiducial variant. "
        "Daughters are selected independently by their own kinematics. Daughter multiplicities and means divide by all parent terminal taus "
        "in the corresponding charge or original decay category, including those with no passing daughter. "
        "Explicit π⁰ is an intermediate topology observable. The stable daughter inventory uses its final products.", "",
        "## Recovered studies", "",
        "| Historical implementation inspected | Recovered or extended here |", "| --- | --- |",
        "| Talk 2 part 1–2 and archived `audit_tau_topology_equalstats.py` | Terminal tau p, pT, θ and cos(θ), stable daughter kinematics, and truth spectra split by stored tau ancestry. |",
        "| Talk 2 part 3 and `audit_pfo_reconstruction_efficiency_equalstats.py` | L_ancestor-only accepted matching vs truth kinematics, split by origin. The denominators are selected MC. |",
        "| Talk 1 and Talk 2 part 3b residual tables and `audit_pid_equalstats.py` | Signed momentum and θ residuals, median, q16, q84 and their half-span. This catalogue applies the stricter Phase 2B singleton response policy. |",
        "| Talk 2 part 4 and `audit_pid_equalstats.py` | Charge-combined conditional type matrix. The added PFO-denominator composition explicitly includes unresolved assignments. |",
        "| Archived `audit_photon_origin_discovery_equalstats.py` and `audit_photon_origin_reco_equalstats.py` | Fine photon origins and kinematic and matching curves for mutually exclusive origin groups, with an inclusive overlay. |",
        "",
        "The v1 catalogue already covered inclusive spectra, multiplicities, tau categories, response ratios and conditional "
        "PFO type. This refinement changes their labelling or scope where documented, and measures the recovered quantities using "
        "current V2 objects and keys. The earlier generator comparisons, association-method comparisons and narrow frozen photon-angle "
        "diagnostics remain historical artifacts.", "",
        "## Photon origin and matching", "",
        "The versioned fine label is `photon_origin_v1`. Tau-chain photons take precedence and retain the π⁰-descendant, immediate tau "
        "daughter unresolved, or other tau descendant label. A non-tau photon qualifies as `explicit_ISR` only if a unique immediate "
        "or nearest non-photon ancestor is an electron or positron whose unbranched same-sign copy chain ends at a parentless "
        "generator-status 3 or 4 beam electron or positron. The root energy must be within 2 GeV of the configured beam energy "
        "and its absolute cos(θ) must exceed 0.999. A null beam-energy setting disables the positive ISR flag.",
        "Parentless photons, unresolved electron/positron and photon-chain parents, and ambiguous multi-parent records remain in "
        "the unresolved non-tau group unless the beam rule passes. Other resolved non-tau parents form their own group. "
        "The exact fine label and stored parent PDGs are in the keyed data. The inclusive overlay repeats the whole population deliberately.", "",
        "| Selection | Inclusive photons | Tau chain | Explicit ISR | Other non-tau | Unresolved non-tau |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for slug, _, caption in selections:
        population = validation["selections"][slug]["photon_groups"]
        report.append(f"| {caption.replace('|cos θ|', 'abs(cos θ)')} | " + " | ".join(f"{population[name]:,}" for name in ORIGIN_GROUPS) + " |")
    report += [
        "", "The matching numerator uses a maintained representative, including a uniquely ranked choice among multiple PFOs. "
        "Exact ties remain ambiguous. Response and the paired type matrix require a singleton. The type matrix is normalized "
        "within each paired truth species. PFO composition divides by all selected PFOs of each stored type and accounts for unresolved ancestry. "
        "These are association and stored-type diagnostics. Matching fractions use selected truth as their denominator before detector "
        "reconstructibility requirements. The intervals use 68.27% Wilson estimates. The response q16–q84 band describes pair spread.", "",
        ("" if extended else "Calibrated PID requires algorithm-tagged hypotheses and linked calibrated dE/dx or TOF inputs. ") +
        "Neutral-hadron response and reconstructed tau-candidate studies require their own validated selections and keyed inputs.", "",
    ]
    if extended:
        report.extend(v3_report(validation, selections, v4=v4))
    if v4:
        report.extend(["", "## Plot presentation", "", angular_note,
                       "The conditional truth-versus-PFO matrix shows percentages only in cells strictly above 10%. "
                       "The signed Δφ histograms use the original display range and binning.", ""])
    (out / "REPORT.md").write_text("\n".join(report))
    repo = Path(__file__).resolve().parents[1]
    manifest = shlex.quote(provenance["manifest"])
    receipt = shlex.quote(provenance["interface_receipt"])
    setup = shlex.quote(provenance["software"]["key4hep_setup"])
    guide = f"""# Reproduce {title if v4 else "the Phase 2B refinement"}

Use a compatible Key4hep analysis environment and the verified manifest and
receipt. The following command uses the campaign's recorded setup. The
Thursday CVMFS view rotates.

```bash
cd {shlex.quote(str(repo))}
source {setup}
replay="$(mktemp -d)"
mkdir "$replay/matplotlib"
MPLCONFIGDIR="$replay/matplotlib" XDG_CACHE_HOME="$replay" \\
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
  python -B scripts/analysis/run_phase2b_catalogue.py \\
    --config {shlex.quote(str(out / "CONFIG.yaml"))} \\
    --manifest {manifest} \\
    --interface-receipt {receipt} \\
    --output-dir "$replay/catalogue"
```

Use a fresh output directory. For another dataset, substitute its final
validated V2 manifest and passing interface receipt. The catalogue YAML sets the
strict thresholds and controls directory names and figure captions. The
provenance records input and code SHA-256 values.

```bash
diff -qr {shlex.quote(str(out / "plots"))} "$replay/catalogue/plots"
diff -qr {shlex.quote(str(out / "tables"))} "$replay/catalogue/tables"
diff -qr {shlex.quote(str(out / "data"))} "$replay/catalogue/data"
```
"""
    (out / "REPRODUCE.md").write_text(guide)
