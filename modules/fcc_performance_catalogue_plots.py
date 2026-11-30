"""Render the V2 performance catalogue from its numerical tables."""

from collections import defaultdict
import math

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.analysis.run_phase2a_performance import METHODS, save_plot

AXIS_LABEL = {
    "p_gev": "Momentum [GeV]", "energy_gev": "Energy [GeV]", "costheta": r"$\cos\theta$",
}
METHOD_COLORS = {METHODS[0]: "#265f9a", METHODS[1]: "#d17818"}
CHARGES = (-1, 1)
MULTIPLICITIES = {
    "mc_visible": "Selected visible MC", "pfos": "All Pandora PFOs",
    "charged_pfos": "Charged Pandora PFOs", "neutral_pfos": "Neutral Pandora PFOs",
}
TAU_MULTIPLICITIES = {
    "visible_charged": "Stable charged daughters", "pi0_in_topology": "Explicit π⁰ in topology",
    "visible_photons": "Stable photon daughters",
}
CHARGE_LABEL = {-1: "τ⁻", 1: "τ⁺"}
CATEGORY_LABEL = {
    "electron_leptonic": "Electron leptonic", "muon_leptonic": "Muon leptonic",
    "hadronic_1prong_no_pi0": "1 prong, 0 π⁰", "hadronic_1prong_one_pi0": "1 prong, 1 π⁰",
    "hadronic_1prong_multiple_pi0": "1 prong, ≥2 π⁰", "hadronic_3prong_no_pi0": "3 prongs, 0 π⁰",
    "hadronic_3prong_with_pi0": "3 prongs, ≥1 π⁰", "other_hadronic": "Other hadronic",
    "other_or_unresolved": "Other or unresolved",
}
OUTCOME_COLORS = {
    "single PFO": "#286d78", "ranked multiple PFOs": "#81a8b2",
    "ambiguous tie": "#db953a", "no assigned PFO": "#a5a2ab",
}


def layout(sample, caption, nrows=1, ncols=1, *, width=9, height=4):
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(width, height), layout="constrained")
    fig.suptitle(f"{sample} · {caption}", fontsize=13, fontweight="semibold")
    return fig, axes.ravel()


def no_entries(ax, message="No entries"):
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center", color="#647180")


def species_order(tables):
    return [row["species"] for row in tables["truth_species"]]


def strip(ax, rows, field, *, color="#287690"):
    positions = np.arange(len(rows))
    ax.bar(positions, [row["count"] for row in rows], color=color)
    ax.set_xticks(positions, [str(row[field]) for row in rows], rotation=45, ha="right")


def truth_pdg(sample, tables):
    truth = tables["truth_signed_pdg"]
    fig, (ax, ax_species) = layout(sample, f"Selected visible MC · {sum(row['count'] for row in truth):,} particles",
                                   1, 2, width=12, height=4.4)
    strip(ax, truth, "pdg")
    ax.set(xlabel="Signed generator PDG", ylabel="MC particles")
    ax.set_yscale("symlog", linthresh=1)
    strip(ax_species, tables["truth_species"], "species")
    ax_species.set(xlabel="Catalogue species", ylabel="MC particles")
    ax_species.set_yscale("symlog", linthresh=1)
    return fig


def event_multiplicity(sample, tables):
    rows = tables["event_multiplicities"]
    total = rows[0]["denominator"]
    fig, axes = layout(sample, f"{total:,} validated events, including zero-PFO events", 2, 2, width=10, height=6.2)
    for ax, (field, label) in zip(axes, MULTIPLICITIES.items(), strict=True):
        block = [row for row in rows if row["group"] == field]
        ax.stairs([row["count"] for row in block], np.arange(len(block) + 1) - .5, color="#287690")
        ax.set(xlabel=f"{label} per event", ylabel="Events", xlim=(-.5, len(block) - .5))
    return fig


def spectra(sample, tables, table, population):
    fig, axes = layout(sample, f"{population} spectra · fractions within each series",
                       1, 3, width=13, height=4.2)
    rows = tables[table]
    for ax, (variable, label) in zip(axes, AXIS_LABEL.items(), strict=True):
        blocks = defaultdict(list)
        for row in rows:
            if row["variable"] == variable:
                blocks[row["group"]].append(row)
        for name, block in blocks.items():
            n = block[0]["denominator"]
            if not n:
                continue
            regular = [row for row in block if type(row["bin"]) is int]
            ax.stairs([row["count"] / n for row in regular],
                      [regular[0]["low"], *(row["high"] for row in regular)], label=f"{name} ({n:,})")
        if not ax.has_data():
            no_entries(ax)
        ax.set(xlabel=label, ylabel="Fraction per bin")
        if variable != "costheta":
            ax.set_xscale("symlog", linthresh=regular[0]["high"] if ax.has_data() else .2)
    if axes[-1].has_data():
        axes[-1].legend(fontsize=8, loc="upper left" if table == "truth_kinematics" else "best")
    return fig


def pfo_codes(sample, tables):
    rows = tables["pfo_signed_type"]
    fig, (ax, ax_charge) = layout(sample, f"Stored Pandora PFO attributes · {sum(row['count'] for row in rows):,} PFOs",
                                   1, 2, width=10, height=4)
    strip(ax, rows, "pdg")
    ax.set(xlabel="Signed PFO type code (EDM4hep PDG field)", ylabel="PFOs")
    ax.set_yscale("symlog", linthresh=1)
    strip(ax_charge, tables["pfo_charge"], "charge_e")
    ax_charge.set(xlabel="PFO charge [e]", ylabel="PFOs")
    return fig


def intervals(ax, x, rows, *, color, label):
    populated = [(pos, row) for pos, row in zip(x, rows, strict=True) if row["fraction"] is not None]
    if not populated:
        return
    positions, block = zip(*populated)
    y = [row["fraction"] for row in block]
    errors = [[max(0, row["fraction"] - row["low68"]) for row in block],
              [max(0, row["high68"] - row["fraction"]) for row in block]]
    ax.errorbar(positions, y, yerr=errors, fmt="o", markersize=3.8, capsize=2.5, color=color, label=label)


def integrated_matching(sample, tables):
    names = species_order(tables)
    fig, (ax,) = layout(sample, "Accepted representative matches · all selected MC per species", width=9.8, height=4.4)
    by_key = {(row["method"], row["species"]): row for row in tables["matching_integrated"]}
    positions = np.arange(len(names))
    for offset, method in zip((-.12, .12), METHODS, strict=True):
        intervals(ax, positions + offset, [by_key[method, name] for name in names],
                  color=METHOD_COLORS[method], label=method)
    ax.set_xticks(positions, [f"{name}\nN={by_key[METHODS[0], name]['denominator']:,}" for name in names])
    ax.set(ylabel="Accepted match fraction", ylim=(-.04, 1.08))
    if ax.has_data():
        ax.legend(loc="lower left")
    else:
        no_entries(ax)
    return fig


def differential_matching(sample, tables, axis):
    names = species_order(tables)
    ncols = min(3, len(names))
    fig, axes = layout(sample, f"Accepted match fraction vs truth {AXIS_LABEL[axis]} · Wilson 68.27%",
                       math.ceil(len(names) / ncols), ncols, width=4 * ncols, height=3 * math.ceil(len(names) / ncols))
    rows = tables["matching_differential"]
    for index, ax in enumerate(axes):
        if index >= len(names):
            ax.set_visible(False)
            continue
        name = names[index]
        selected = [row for row in rows if row["species"] == name and row["variable"] == axis]
        visible = [row for row in selected if math.isfinite(row["high"])]
        edges = [row["low"] for row in visible] + [row["high"] for row in visible]
        n = sum(row["denominator"] for row in selected if row["method"] == METHODS[0])
        for method in METHODS:
            block = [row for row in visible if row["method"] == method]
            centers = [(row["low"] + row["high"]) / 2 for row in block]
            intervals(ax, centers, block, color=METHOD_COLORS[method], label=method)
        if not ax.has_data():
            no_entries(ax, "No populated bins" if n else "No selected MC")
        ax.set(title=f"{name} · N={n:,}", xlabel=f"Truth {AXIS_LABEL[axis]}", ylabel="Match fraction",
               ylim=(-.04, 1.08), xlim=(min(edges), max(edges)))
        if axis != "costheta":
            ax.set_xscale("symlog", linthresh=visible[0]["high"])
    handles, labels = next((ax.get_legend_handles_labels() for ax in axes if ax.has_data()), ([], []))
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return fig


def truth_outcomes(sample, tables):
    rows = tables["truth_match_outcomes"]
    names = species_order(tables)
    fig, axes = layout(sample, "Selected-MC association outcomes · conditional on species", 1, 2, width=12, height=4.6)
    by_key = {(row["method"], row["species"], row["outcome"]): row for row in rows}
    positions = np.arange(len(names))
    for ax, method in zip(axes, METHODS, strict=True):
        bottom = np.zeros(len(names))
        for outcome, color in OUTCOME_COLORS.items():
            fractions = [by_key[method, name, outcome]["fraction"] or 0 for name in names]
            ax.bar(positions, fractions, bottom=bottom, color=color, label=outcome)
            bottom += fractions
        labels = [name if sum(by_key[method, name, o]["numerator"] for o in OUTCOME_COLORS) else f"{name}\nN=0"
                  for name in names]
        ax.set_xticks(positions, labels, rotation=25, ha="right")
        ax.set(title=method, ylabel="Fraction of selected MC", ylim=(0, 1.03))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    return fig


def raw_links(sample, tables):
    rows = tables["pfo_positive_mc_contributors"]
    fig, axes = layout(sample, f"PFO-level link diagnostics · {rows[0]['denominator']:,} PFOs",
                       1, 3, width=12, height=4.6)
    axes[0].stairs([row["count"] for row in rows], np.arange(len(rows) + 1) - .5, color="#287690")
    axes[0].set(xlabel="Distinct MC endpoints with positive weight", ylabel="PFOs", title="Raw RecoMCTruthLink")
    axes[0].set_yscale("symlog", linthresh=1)
    for ax, method in zip(axes[1:], METHODS, strict=True):
        block = [row for row in tables["pfo_link_status"] if row["method"] == method]
        ax.barh([row["status"].replace("_", " ") for row in block], [row["numerator"] for row in block], color=METHOD_COLORS[method])
        ax.set(xlabel="PFOs", title=method)
        ax.set_xscale("symlog", linthresh=1)
    return fig


def response_histogram(sample, tables):
    fig, axes = layout(sample, "Exclusive L_ancestor PFO pairs · per-pair response", 1, 2, width=10.5, height=4.3)
    for ax, group, label in zip(axes, ("charged", "photon"), ("PFO / MC momentum", "PFO / MC energy"), strict=True):
        rows = [row for row in tables["exclusive_response_distributions"] if row["group"] == group]
        n = rows[0]["denominator"]
        regular = rows[1:-1]
        if n:
            ax.stairs([row["count"] / n for row in regular],
                      [regular[0]["low"], *(row["high"] for row in regular)], color="#287690")
            ax.set_yscale("log")
        else:
            no_entries(ax)
        ax.set(title=f"{group.title()} · N={n:,} · {rows[0]['count'] + rows[-1]['count']:,} outside view",
               xlabel=label, ylabel="Fraction per bin")
    return fig


def response_trends(sample, tables):
    rows = tables["exclusive_response_trends"]
    fig, axes = layout(sample, f"Exclusive PFO response · median and q16–q84 · minimum {rows[0]['min_trend_pairs']} pairs/bin",
                       2, 2, width=10.5, height=6.8)
    selections = (("charged", "p_gev"), ("charged", "costheta"), ("photon", "energy_gev"), ("photon", "costheta"))
    for ax, (group, axis) in zip(axes, selections, strict=True):
        full = [row for row in rows if (row["group"], row["axis"]) == (group, axis)]
        block = [row for row in full if math.isfinite(row["high"])]
        centers = [(row["low"] + row["high"]) / 2 for row in block]
        medians = np.array([row["median"] for row in block], dtype=float)
        if np.any(np.isfinite(medians)):
            ax.axhline(1, color="#929aa3", linewidth=.8)
            ax.plot(centers, medians, "o-", color="#286d78", markersize=4)
            ax.fill_between(centers, np.array([row["q16"] for row in block], dtype=float),
                            np.array([row["q84"] for row in block], dtype=float), color="#92bec5", alpha=.65)
        else:
            no_entries(ax, "No bins meet minimum population")
        ax.set(title=f"{group.title()} · {sum(row['N'] for row in full):,} pairs",
               xlabel=f"Truth {AXIS_LABEL[axis]}", ylabel="Momentum ratio" if group == "charged" else "Energy ratio",
               xlim=(block[0]["low"], block[-1]["high"]))
        if axis != "costheta":
            ax.set_xscale("symlog", linthresh=block[0]["high"])
    return fig


def tau_categories(sample, tables):
    rows = tables["tau_categories"]
    fig, (ax,) = layout(sample, "Generator terminal tau composition · exclusive categories", width=9.2, height=5.3)
    labels = list(CATEGORY_LABEL.values())
    positions = np.arange(len(labels))
    for charge, offset, color in zip(CHARGES, (-.18, .18), ("#286d78", "#d17818"), strict=True):
        block = [row for row in rows if row["tau_charge_e"] == charge]
        ax.barh(positions + offset, [row["fraction"] or 0 for row in block], height=.34, color=color,
                label=f"{CHARGE_LABEL[charge]} (N={block[0]['denominator']:,})")
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set(xlabel="Fraction within tau charge")
    ax.legend(loc="lower right")
    return fig


def tau_multiplicities(sample, tables):
    rows = tables["tau_multiplicities"]
    fig, axes = layout(sample, "Generator terminal tau multiplicities · fractions within each charge",
                       1, 3, width=12.3, height=4.1)
    for ax, (field, label) in zip(axes, TAU_MULTIPLICITIES.items(), strict=True):
        for charge, color in zip(CHARGES, ("#286d78", "#d17818"), strict=True):
            block = [row for row in rows if row["tau_charge_e"] == charge and row["group"] == field]
            n = block[0]["denominator"]
            if n:
                ax.stairs([row["count"] / n for row in block], np.arange(len(block) + 1) - .5,
                          color=color, label=f"{CHARGE_LABEL[charge]} (N={n:,})")
        ax.set(xlabel=f"{label} per tau", ylabel="Fraction of terminal taus")
    if axes[-1].has_data():
        axes[-1].legend()
    return fig


def heatmap(ax, values, xlabels, ylabels, colorbar, fig, *, vmax=None):
    palette = plt.colormaps["Blues"].copy()
    palette.set_bad("#eeeeef")
    drawn = ax.imshow(values, aspect="auto", interpolation="nearest", cmap=palette, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    fig.colorbar(drawn, ax=ax, label=colorbar)


def tau_products(sample, tables):
    detail = tables["tau_visible_products_by_pdg"]
    summary = tables["tau_topology_summary"]
    fig, (ax, ax_topo) = layout(sample, "Stable daughters owned by one terminal generator tau",
                                 1, 2, width=13.3, height=5.2)
    pdgs = sorted({row["pdg"] for row in detail})
    positions = np.arange(len(pdgs))
    for charge, offset, color in zip(CHARGES, (-.19, .19), ("#286d78", "#d17818"), strict=True):
        counts = [sum(row["particles"] for row in detail if (row["tau_charge_e"], row["pdg"]) == (charge, pdg))
                  for pdg in pdgs]
        ax.bar(positions + offset, counts, width=.36, color=color, label=CHARGE_LABEL[charge])
    ax.set_xticks(positions, pdgs, rotation=50, ha="right")
    ax.set(xlabel="Signed generator PDG", ylabel="Stable daughters")
    ax.set_yscale("symlog", linthresh=1)
    ax.legend()
    values = []
    for category in CATEGORY_LABEL:
        group = [row for row in summary if row["category"] == category and row["taus"]]
        n = sum(row["taus"] for row in group)
        fields = ("mean_visible_charged", "mean_visible_photons", "mean_exclusive_selected_truth")
        if not n:
            values.append([np.nan] * 3)
            continue
        charged, photons, total = (sum(row[field] * row["taus"] for row in group) / n for field in fields)
        values.append([charged, photons, max(0, total - charged - photons)])
    heatmap(ax_topo, values, ["Charged", "Photon", "Other neutral"], list(CATEGORY_LABEL.values()),
            "Mean stable daughters per tau", fig)
    ax_topo.set(title="Both charges combined")
    return fig


def tau_kaons(sample, tables):
    rows = tables["tau_kaons"]
    fig, (ax,) = layout(sample, "Generator kaons anywhere in terminal tau decay tree", width=8.7, height=4.1)
    for charge, offset, color in zip(CHARGES, (-.16, .16), ("#286d78", "#d17818"), strict=True):
        block = [row for row in rows if row["tau_charge_e"] == charge]
        n = block[0]["denominator"]
        intervals(ax, np.arange(3) + offset, block, color=color, label=f"{CHARGE_LABEL[charge]} (N={n:,})")
    ax.set_xticks(range(3), ["Charged K", "Neutral K", "Either"])
    ax.set(ylabel="Fraction within tau charge", ylim=(0, None))
    if ax.has_data():
        ax.legend()
    else:
        no_entries(ax)
    return fig


def type_matrix(sample, tables):
    rows = tables["paired_truth_pfo_type"]
    names = species_order(tables)
    fig, (ax,) = layout(sample, "Stored PFO type conditional on a single L_ancestor PFO", width=10, height=4.7)
    pdgs = sorted({row["pfo_type_pdg"] for row in rows})
    if not pdgs:
        no_entries(ax, "No PFOs")
        return fig
    bins = {(row["species"], row["pfo_type_pdg"]): row for row in rows}
    values = np.array([[bins[name, pdg]["fraction"] for pdg in pdgs] for name in names], dtype=float)
    names = [f"{name} (N={bins[name, pdgs[0]]['denominator']:,})" for name in names]
    heatmap(ax, values, pdgs, names, "Fraction per matched MC species", fig, vmax=1)
    ax.set(xlabel="Signed PFO type code (EDM4hep PDG field)", ylabel="Selected MC species")
    return fig


# Stable IDs form part of the catalogue. Grouped IDs share a multi-panel figure.
PLOTS = (
    ("A1", "truth_species.png", truth_pdg, "Signed generator PDG and catalogue species", "Selected MC count",
     "One row per selected MCParticle. Configured absent PDGs have zero counts.", "MCParticles", "truth_signed_pdg, truth_species", "EXISTING BUT NEEDS EXTENSION", "Only the observed signed-PDG table existed."),
    ("A2, B1, B2", "event_multiplicities.png", event_multiplicity, "Counts of selected MC, all PFOs, charged PFOs and neutral PFOs per event", "Events",
     "All validated event keys, including zero-PFO events. PFO charge splits use the EDM4hep charge field.", "MCParticles, PandoraPFOs, V2 events", "event_multiplicities", "EXISTING BUT NEEDS EXTENSION", "PFO multiplicities were plotted. MC-visible multiplicity was the x axis of the joint MC-versus-PFO histogram."),
    ("A3, A4", "truth_kinematics.png", lambda s, t: spectra(s, t, "truth_kinematics", "Selected visible MC"),
     "MC momentum [GeV], energy [GeV] and cos(θ)", "Fraction of selected MC in each species per bin",
     "All selected MC in the named species. Energy and momentum overflow is recorded in the CSV.", "MCParticles", "truth_kinematics", "MISSING", "Matching fractions against momentum and angle existed. Standalone spectra did not."),
    ("B3", "pfo_charge_and_type.png", pfo_codes, "Signed PFO type code and per-PFO charge [e]", "PFO count",
     "All Pandora PFOs. The type code is the stored PDG field.", "PandoraPFOs", "pfo_signed_type, pfo_charge", "MISSING", "Only the event net charge was plotted."),
    ("B4", "pfo_kinematics.png", lambda s, t: spectra(s, t, "pfo_kinematics", "Pandora PFO"),
     "PFO momentum [GeV], energy [GeV] and cos(θ)", "Fraction per bin within all, charged or neutral PFOs",
     "All PFOs in each series. The undefined angle for zero momentum stays in the denominator and receives its own CSV row.", "PandoraPFOs", "pfo_kinematics", "MISSING", "The response pair table covered a restricted PFO subset."),
    ("C1, C4", "matching_integrated.png", integrated_matching, "Selected MC species", "Accepted match fraction with 68.27% Wilson interval",
     "Selected MC per species. Numerator is the maintained accepted representative for each L method. Empty species have no marker.", "MCParticles, exported L_direct and L_ancestor", "matching_integrated", "EXISTING BUT NEEDS EXTENSION", "Integrated methods were plotted side by side. Phase 2A omitted absent species."),
    ("C2a", "matching_vs_momentum.png", lambda s, t: differential_matching(s, t, "p_gev"),
     "Truth momentum [GeV]", "Accepted match fraction with 68.27% Wilson interval",
     "Both L methods, selected MC in bin and species. CSV preserves overflow and empty bins.", "MCParticles, exported L assignments", "matching_differential", "EXISTING BUT NEEDS EXTENSION", "Phase 2A plotted only L_ancestor for four species."),
    ("C2b", "matching_vs_energy.png", lambda s, t: differential_matching(s, t, "energy_gev"),
     "Truth energy [GeV]", "Accepted match fraction with 68.27% Wilson interval",
     "Both L methods, selected MC in bin and species. CSV preserves overflow and empty bins.", "MCParticles, exported L assignments", "matching_differential", "MISSING", "Phase 2A had no energy-binned matching."),
    ("C3", "matching_vs_costheta.png", lambda s, t: differential_matching(s, t, "costheta"),
     "Truth cos(θ)", "Accepted match fraction with 68.27% Wilson interval",
     "Both L methods, selected MC in bin and species, including the rightmost angular endpoint.", "MCParticles, exported L assignments",
     "matching_differential", "EXISTING BUT NEEDS EXTENSION", "Phase 2A plotted only L_ancestor for four species."),
    ("C5a", "truth_match_outcomes.png", truth_outcomes, "MC species and L method", "Fraction of selected MC in each association outcome",
     "Outcomes distinguish a single PFO, an accepted ranked representative from several PFOs, an exact tie and no assigned PFO.", "MCParticles, exported L assignments", "truth_match_outcomes", "EXISTING BUT NEEDS EXTENSION", "Phase 2A listed unmatched and ambiguous counts in tables only."),
    ("C5b", "pfo_link_diagnostics.png", raw_links, "Positive-weight distinct raw MC endpoints per PFO and exported status", "PFO count",
     "All Pandora PFOs. Raw multiplicity counts distinct MC endpoints with positive relation weight.", "RecoMCTruthLink, exported L assignments", "pfo_positive_mc_contributors, pfo_link_status", "EXISTING BUT NEEDS EXTENSION", "Raw contribution and assignment status counts were reported without a plot."),
    ("C6, C7", "exclusive_pfo_response.png", response_histogram, "Charged PFO/MC momentum and photon PFO/MC energy (ratios)", "Fraction of selected exclusive pairs per bin",
     "Exactly one L_ancestor PFO. Charged pairs require equal charge. Photons require a neutral PFO with code 22. Positive finite energies and momenta.", "MCParticles, PandoraPFOs, L_ancestor", "exclusive_response_distributions", "EXISTING", "Phase 2A already plotted the same exclusive response selections."),
    ("C8", "exclusive_response_trends.png", response_trends, "Truth charged momentum [GeV], photon energy [GeV], and truth cos(θ)", "Median response ratio with q16–q84 band",
     "Same exclusive pairs as C6/C7. CSV records bin populations and central 68% halfwidth. Empty or sparse bins have no estimator.", "MCParticles, PandoraPFOs, L_ancestor", "exclusive_response_trends", "MISSING", "Only response integrated by species or charge class existed."),
    ("D1, D6", "tau_decay_categories.png", tau_categories, "Exclusive terminal generator tau category", "Fraction within tau charge",
     "One category per terminal tau. One-prong hadronic modes have separate 0, 1 and ≥2 explicit π⁰ bins.", "MCParticles generator daughters", "tau_categories", "EXISTING BUT NEEDS EXTENSION", "Phase 2A combined charges and grouped all one-prong modes with π⁰."),
    ("D2, D3", "tau_visible_multiplicities.png", tau_multiplicities, "Stable charged daughters, explicit topology π⁰ and stable photon daughters per tau", "Fraction within tau charge",
     "All terminal taus. Stable daughters must belong to one terminal tau. Topology π⁰ and final photons are separate observables.", "MCParticles generator daughters", "tau_multiplicities", "EXISTING BUT NEEDS EXTENSION", "Phase 2A persisted prong and π⁰ counts without multiplicity figures."),
    ("D4, D7", "tau_visible_products.png", tau_products, "Signed stable-daughter PDG and topology by stable product class", "Daughter count or mean per tau",
     "Selected stable descendants belonging to one terminal tau. The count plot splits tau charges. The heatmap combines both charges.", "MCParticles generator daughters", "tau_visible_products_by_pdg, tau_topology_summary", "EXISTING BUT NEEDS EXTENSION", "Phase 2A had topology means but did not persist signed stable-daughter PDGs."),
    ("D5", "tau_kaon_presence.png", tau_kaons, "Charged K, neutral K and either anywhere in the terminal decay tree", "Fraction within tau charge",
     "All terminal taus. Charged and neutral categories can overlap. The union counts each tau once.", "MCParticles generator daughters", "tau_kaons", "EXISTING BUT NEEDS EXTENSION", "Phase 2A tabulated the union only."),
    ("E1, E2", "truth_vs_pfo_type.png", type_matrix, "Signed PFO type code and selected MC species", "Fraction within paired truth species",
     "Exactly one L_ancestor PFO per selected truth. All stored PFO codes enter, without the response selection's charge or photon-code requirement.", "MCParticles, PandoraPFOs, L_ancestor", "paired_truth_pfo_type", "MISSING", "Phase 2A discussed PID limits without a type cross-tab."),
)


def write_plots_and_docs(output, sample, tables, validation):
    plots = output / "plots"
    plots.mkdir()
    catalogue = [
        "# Phase 2B plot catalogue", "",
        "Phase 2A status describes the prior artifact. Every listed Phase 2B figure was regenerated from the validated V2 input. "
        "Table names refer to CSV files in `tables/`.", "",
        "| ID | Observable and X units | Y and units | Selection and denominator | Source | Numerical table | Phase 2A | Phase 2B |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    gallery = [
        "# Phase 2B plot gallery", "",
        f"{sample} provides {validation['events']:,} validated events. The figures demonstrate the available studies. "
        "The plot catalogue records the selections and table locations.", "",
        "[Plot catalogue](PLOT_CATALOG.md) · [Technical report](REPORT.md)", "",
    ]
    sections = {"A": "MC truth and event multiplicity", "B": "Reconstructed PFOs", "C": "Association and response",
                "D": "Generator tau decay", "E": "Stored PFO type"}
    section = None
    verified = {}
    for ids, filename, render, x, y, selection, source, table_names, status, _ in PLOTS:
        save_plot(render(sample, tables), plots, filename)
        with Image.open(plots / filename) as figure:
            size = figure.size
            figure.verify()
        verified[filename] = {"ids": ids, "width_px": size[0], "height_px": size[1]}
        source_tables = ", ".join(f"[{name}](tables/{name}.csv)" for name in table_names.split(", "))
        catalogue.append(f"| {ids} | {x} | {y} | {selection} | {source} | {source_tables} | {status} | "
                         f"COMPLETE · [Figure](plots/{filename}) |")
        if section != ids[0]:
            section = ids[0]
            gallery.extend([f"## {sections[section]}", ""])
        gallery.extend([f"### {ids} · {filename.removesuffix('.png').replace('_', ' ').capitalize()}",
                        "", selection, "", f"[Open figure](plots/{filename})", ""])
    catalogue.extend([
        "| E3 | Calibrated CPID, dE/dx and TOF likelihoods | — | Requires algorithm-tagged PID records and calibrated input observables | REC and tagger outputs | — | DEFERRED | DEFERRED |",
        "| D8 | Reconstructed tau-candidate performance | — | Requires a validated candidate collection, truth matching and candidate denominator | Tau-reconstruction analysis | — | DEFERRED | DEFERRED |",
        "", "Momentum, energy and angle binning is configured in `CONFIG.yaml`. All numerical populations are in `tables/` "
        "and canonical identity keys are retained in `data/`.", "",
    ])
    (output / "PLOT_CATALOG.md").write_text("\n".join(catalogue))
    (output / "PLOT_GALLERY.md").write_text("\n".join(gallery))
    write_report(output, sample, validation, len(verified))
    return verified


def write_report(output, sample, validation, figures):
    n = validation
    absent = ", ".join(n["empty_configured_species"]) or "none"
    report = [
        "# Phase 2B analysis framework", "",
        f"The catalogue ran on **{sample}**. It produced **{figures} figures** from {n['events']:,} validated events "
        f"and {n['pfos']:,} distinct Pandora PFOs. It retained {len(n['zero_pfo_event_keys'])} event keys with no PFOs. "
        f"The keyed data contain {n['truth_particles']:,} selected MC particles and {n['terminal_taus']:,} terminal generator taus.", "",
        "[Plot catalogue](PLOT_CATALOG.md) · [Gallery](PLOT_GALLERY.md) · [Receipt](OUTPUT_VALIDATION.json) · [Commands](REPRODUCE.md)", "",
        "## Phase 2A audit", "",
        "The Phase 2A report, runner, CSV and Parquet inventories, four PNGs, and validation receipt were reviewed. "
        "The prior runner used the V2 REC and assignment products directly, with selections and plotting bins set in code.", "",
        "| Actual Phase 2A figure | Inputs, selection and denominator | Phase 2B change |",
        "| --- | --- | --- |",
        "| `event_multiplicities.png` | REC MCParticles and PandoraPFOs, all V2 event keys. All/charged/neutral PFO distributions, event net-charge distribution and joint selected-MC vs PFO multiplicity. | A separate truth multiplicity panel and new object-level charge/type and kinematic plots. |",
        "| `matching_by_species.png` | Exported L assignments inverted with TausFCCee's ranked representative. All selected MC per species or bin. Integrated plot used both L methods. Differential panels used L_ancestor for four species. | Both methods per bin with intervals and explicit empty species and bins. Added energy. |",
        "| `pfo_response.png` | REC kinematics of exclusive L_ancestor pairs. Equal-charge charged pairs and neutral PFO PDG 22 for photons. Each ordinate used the corresponding selected-pair population. | Same selection and added response trends. |",
        "| `tau_decay_composition.png` | Generator-daughter graph. Exclusive terminal tau categories combined both charges. Explicit π⁰ could change the category. | Split by charge and π⁰ multiplicity. Added stable daughter, kaon and topology views. |",
        "",
        "| Status | Phase 2A study |", "| --- | --- |",
        "| EXISTING | Event-level total/charged/neutral PFO multiplicities and net charge. Integrated exclusive charged/photon response. |",
        "| EXISTING BUT NEEDS EXTENSION | Truth PDG rows, joint MC/PFO multiplicity, L_direct versus L_ancestor matching, outcome counts, decay categories, per-tau multiplicities and inclusive kaon flag. |",
        "| MISSING | Standalone MC and all-PFO spectra, PFO-level charge/type spectra, energy-binned matching, response trends, stable daughter PDGs, and a conditional PFO type cross-tab. |",
        "| DEFERRED | Calibrated PID and reconstructed tau-candidate performance. |",
        "", "## Reused and extended", "",
        "The Phase 2B runner reuses the Phase 2A V2 product and checksum checks, REC traversal, stable-truth selection, ranked "
        "representative, Wilson intervals, generator tau graph and exclusive-response pairing. It captures extra kinematic, "
        "association and decay fields during the same REC pass. The configuration supplies the displayed signed-PDG species, "
        "binning, response windows and the minimum trend population. The figures use the same rows as the CSV tables.", "",
        "## Definitions and caveats", "",
        "- Selected visible MC uses `selected_truth_v1`. Generator status is 1, momentum is at least 10⁻¹⁰ GeV, "
        "and electron, muon and tau neutrinos are excluded. The reader checks for selected status-1 mothers with selected generator descendants. "
        f"Configured species with no selected entries in this run: {absent}.",
        "- L_direct assigns a PFO to an immediate MC contributor. L_ancestor retains a selected direct target or maps to a unique selected ancestor. "
        "Accepted representatives use the existing track and cluster weight ranking. An exact tie stays ambiguous. "
        "A representative selected from several PFOs is distinguished from a singleton.",
        "- Matching fractions use selected MC per species and bin, before fiducial or reconstructibility requirements. "
        "Wilson intervals (68.27%) are descriptive and treat entries as independent. Empty bins have blank fractions and intervals. "
        "Momentum and energy overflow starts at the final configured edge. The angular endpoint cos(θ)=1 enters the last bin.",
        "- Response requires one L_ancestor PFO and the Phase 2A charge or photon-code selection. "
        "The shared selection excludes non-positive energies and zero PFO momentum. Phase 2B excludes nonfinite response values. "
        "The trend band is the sample's q16–q84 spread. The CSV also gives (q84−q16)/2 and the bin population. "
        "The response is for selected PFO pairs and combines their reconstruction effects.",
        "- Tau charge follows the signed generator PDG. Terminal taus have no generator tau daughter. "
        "The maintained topology traversal stops at explicit π⁰ or terminal/selected decay nodes. "
        "A separate stable-daughter inventory follows the generator tree and stores selected descendants owned by exactly one terminal tau. "
        "Photons and topology π⁰ are counted separately. Charged and neutral kaon presence can overlap.",
        f"- Response uses {n['exclusive_response_pairs']:,} pairs. The type table uses {n['exclusive_type_pairs']:,} L_ancestor singletons "
        "before the response-specific charge, type and kinematic requirements. The plotted rows are normalized by paired MC species. "
        "The output also retains raw signed PFO codes and truth PDGs.",
        "", "## Deferred studies", "",
        "- Calibrated PID requires per-PFO algorithm identifiers, hypotheses or scores, validated calibration and tags, and linked dE/dx or TOF measurements for those studies. "
        "The catalogue measures the stored Pandora type code and makes no calibrated PID inference.",
        "- Reconstructed tau-candidate performance requires a defined candidate product, stable tau-to-candidate matching and an explicit candidate-level denominator. "
        "The generator-daughter and PFO association inventories provide inputs for that work.",
        "", "## Next development iteration", "",
        "Define a versioned tau-candidate product with constituent PFO keys and a truth-to-candidate match contract. "
        "That would let the same catalogue report candidate-level quantities by the generator categories already available here.", "",
    ]
    (output / "REPORT.md").write_text("\n".join(report))
