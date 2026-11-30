"""L_ancestor catalogue with independent truth, PFO, tau and daughter selections."""

from collections import Counter, defaultdict
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import yaml

from modules.fcc_catalogue_v3 import PHOTON_COHORTS, azimuth, complement, pandora_matrices, signed_delta_phi_mrad
from modules.fcc_truth_definitions import (
    PHOTON_ORIGIN_VERSION, _ancestor_indices, descriptive_photon_origin, photon_origin_v1,
)
from scripts.analysis.run_phase2a_performance import collect, digest, fraction, kine_particle, matching_tables, require
from scripts.analysis.run_phase2b_catalogue import (
    AXES, CHARGES, KEY_FIELDS, REPO, TAU_CATEGORIES, CatalogueInventory, discrete_table,
    event_key, prepare_tables, signed_inventory, spectra, validate_scope, write_outputs,
)

ANCESTOR = ("L_ancestor",)
ORIGIN_GROUPS = (
    "Inclusive", "Tau chain", "ISR (beam-chain evidence)", "Other non-tau", "Unresolved non-tau",
)
TAU_KINEMATICS = ("p_gev", "pt_gev", "theta_deg", "costheta")
KNOWN_TYPES = {
    11: "Electron", 13: "Muon", 22: "Photon", 130: "K0L", 211: "Charged pion",
    310: "K0S", 321: "Charged kaon", 2112: "Neutron", 2212: "Proton", 3122: "Lambda",
}
SIGNED_LABELS = {
    11: "e⁻", -11: "e⁺", 13: "μ⁻", -13: "μ⁺", 22: "γ", 130: "K⁰L", 211: "π⁺", -211: "π⁻",
    310: "K⁰S", 321: "K⁺", -321: "K⁻", 2112: "n", -2112: "n̄", 2212: "p", -2212: "p̄",
    3122: "Λ", -3122: "Λ̄",
}
RESIDUALS = {"momentum_residual": "dp_over_p", "theta_residual_mrad": "dtheta_mrad"}
AZIMUTHAL_RESIDUAL = {"phi_residual_mrad": "dphi_mrad"}


def type_label(code):
    return KNOWN_TYPES.get(abs(code), f"PDG {abs(code)}")


def selection_specs(config):
    selections = config["selections"]
    require(set(selections) == {"inclusive", "fiducial"} and selections["inclusive"] == {},
            "Expected an uncut inclusive mode and a configured fiducial mode")
    cuts = selections["fiducial"]
    require(set(cuts) == {"p_min_gev", "abs_costheta_max"}, "Configure both fiducial thresholds")
    p, angle = cuts["p_min_gev"], cuts["abs_costheta_max"]
    require(math.isfinite(p) and p >= 0 and math.isfinite(angle) and 0 < angle <= 1,
            "Invalid fiducial thresholds")

    def slug(value, separator=""):
        return format(Decimal(str(value)).normalize(), "f").replace(".", separator)

    return [
        ("inclusive", {}, "Inclusive"),
        (f"fiducial_p{slug(p, 'p')}_costheta{slug(angle)}", cuts,
         f"Fiducial p > {p:g} GeV, |cos θ| < {angle:g}"),
    ]


def accepted(row, cuts):
    if not cuts:
        return True
    angle = row["costheta"]
    return (angle is not None and row["p_gev"] > cuts["p_min_gev"]
            and abs(angle) < cuts["abs_costheta_max"])


def beam_emitter(parents, pdgs, index):
    immediate = parents[index]
    if len(immediate) == 1 and abs(pdgs[immediate[0]]) == 11:
        return immediate[0]
    frontier, seen = set(immediate), {index}
    while frontier:
        non_photons = {i for i in frontier if pdgs[i] != 22}
        if non_photons:
            if len(non_photons) == 1:
                emitter = next(iter(non_photons))
                return emitter if abs(pdgs[emitter]) == 11 else None
            return None
        seen.update(frontier)
        frontier = {parent for i in frontier for parent in parents[i]} - seen
    return None


def beam_evidence(parents, pdgs, emitter, beam_energy, properties):
    if emitter is None or beam_energy is None:
        return None, False
    sign = pdgs[emitter]
    root = emitter
    while True:
        copies = [i for i in parents[root] if pdgs[i] == sign]
        if len(copies) > 1:
            return None, False
        if not copies:
            break
        root = copies[0]
    status, energy, angle = properties(root)
    positive = (not parents[root] and status in (3, 4) and
                abs(energy - beam_energy) < 2.0 and abs(angle) > .999)
    return root, positive


def classify_photon(parents, pdgs, index, ancestors, beam_energy, properties):
    tau = any(abs(pdgs[i]) == 15 for i in ancestors)
    immediate = [pdgs[i] for i in parents[index]]
    description = descriptive_photon_origin(
        tau_origin=tau, pi0_ancestor=any(pdgs[i] == 111 for i in ancestors),
        direct_tau_daughter=len(immediate) == 1 and abs(immediate[0]) == 15,
        immediate_parent_pdgs=immediate,
    )
    emitter = None if tau else beam_emitter(parents, pdgs, index)
    root, positive = beam_evidence(parents, pdgs, emitter, beam_energy, properties)
    origin = photon_origin_v1(description, positive)
    if tau:
        group = "Tau chain"
    elif positive:
        group = "ISR (beam-chain evidence)"
    elif origin == "resolved_non_tau_other" and description == "other_resolved_non_tau":
        group = "Other non-tau"
    else:
        group = "Unresolved non-tau"
    return {"photon_origin": origin, "photon_origin_group": group, "photon_description": description,
            "beam_chain_positive": positive, "beam_emitter_index": emitter, "beam_root_index": root,
            "photon_parent_pdgs": immediate}


def extra_kinematics(particle, with_phi=False):
    kine = kine_particle(particle)
    values = {"pt_gev": kine["pt"], "theta_deg": kine["theta"], "costheta": kine["costheta"] if kine["p"] else None,
              "p_gev": kine["p"], "energy_gev": kine["energy"]}
    if with_phi:
        values["phi_rad"] = azimuth(kine)
    return values


class RefinementInventory(CatalogueInventory):
    def __init__(self, beam_energy, with_phi=False):
        super().__init__()
        self.beam_energy = beam_energy
        self.with_phi = with_phi

    def event(self, event, mc, selected, pfos, assignments, positive_raw):
        super().event(event, mc, selected, pfos, assignments, positive_raw)
        key = event_key(event)
        parents = [[int(obj.getObjectID().index) for obj in particle.getParents()] for particle in mc]
        pdgs = [int(particle.getPDG()) for particle in mc]

        def properties(i):
            kine = kine_particle(mc[i])
            angle = kine["costheta"] if kine["p"] else 0
            return int(mc[i].getGeneratorStatus()), kine["energy"], angle

        for index in sorted(selected):
            ancestors = _ancestor_indices(parents, index)
            truth = self.truth[(*key, index)]
            truth.update(extra_kinematics(mc[index], self.with_phi))
            truth["tau_origin"] = any(abs(pdgs[i]) == 15 for i in ancestors)
            photon = classify_photon(parents, pdgs, index, ancestors, self.beam_energy, properties) if pdgs[index] == 22 else {}
            # Every row has the same Arrow schema even if the first particle is not a photon.
            for field in ("photon_origin", "photon_origin_group", "photon_description",
                          "beam_chain_positive", "beam_emitter_index", "beam_root_index", "photon_parent_pdgs"):
                truth[field] = photon.get(field)
        for index in range(len(pfos)):
            pfo = self.pfos[(*key, index)]
            if self.with_phi:
                pfo["phi_rad"] = azimuth(kine_particle(pfos[index]))
            row = assignments[index][1]
            pfo["ancestor_truth_pdg"] = row["ancestor_mc_pdg"]
            pfo["ancestor_truth_index"] = row["ancestor_mc_index"]
            pfo.pop("direct_status")

    def decay(self, row, mc, exclusive_visible, descendants):
        daughters = {i for i in exclusive_visible if int(mc[i].getPDG()) != 111}
        row["excluded_status1_pi0"] = len(exclusive_visible - daughters)
        row["exclusive_selected_truth"] -= row["excluded_status1_pi0"]
        begin = len(self.tau_products)
        super().decay(row, mc, daughters, descendants)
        row.update(extra_kinematics(mc[row["tau_index"]], self.with_phi))
        for product in self.tau_products[begin:]:
            product.update(extra_kinematics(mc[product["truth_index"]], self.with_phi))


def count_categories(rows, category, states):
    counts = Counter(category(row) for row in rows)
    return [{"category": label, "count": counts[label], "denominator": len(rows)}
            for label in dict.fromkeys([*states, *sorted(counts)])]


def selected_events(events, truth, pfos):
    truth_counts = Counter(key[:3] for key in truth)
    pfo_counts = Counter(event_key(row) for row in pfos)
    charged = Counter(event_key(row) for row in pfos if row["charge_e"])
    return [{**event, "mc_visible": truth_counts[event_key(event)], "pfos": pfo_counts[event_key(event)],
             "charged_pfos": charged[event_key(event)],
             "neutral_pfos": pfo_counts[event_key(event)] - charged[event_key(event)]} for event in events]


def daughter_tables(taus, products, *, moments=False):
    by_tau = defaultdict(list)
    signed = Counter()
    composition = Counter()
    squares = Counter()
    tau_counts = Counter(row["category"] for row in taus)
    signed_counts = Counter((row["tau_charge_e"], row["category"]) for row in taus)
    columns = ["Electron", "Muon", "Charged pion", "Charged kaon", "Photon", "Other charged"]

    def product_species(row):
        name = type_label(row["pdg"])
        return name if name in columns else ("Other charged" if row["charge_e"] else "Other neutral")

    for row in products:
        by_tau[(*event_key(row), row["tau_index"])].append(row)
        signed[row["tau_charge_e"], row["category"], row["pdg"]] += 1
        composition[row["category"], product_species(row)] += 1
    if any(name == "Other neutral" for _, name in composition):
        columns.append("Other neutral")

    pdgs = sorted({row["pdg"] for row in products})
    signed_rows = [{"tau_charge_e": charge, "category": cat, "pdg": pdg,
                    "particles": signed[charge, cat, pdg], "taus": signed_counts[charge, cat]}
                   for charge in CHARGES for cat in TAU_CATEGORIES for pdg in pdgs]
    composition_rows = [{"category": cat, "species": name, "taus": tau_counts[cat],
                         "particles": composition[cat, name],
                         "mean_per_tau": composition[cat, name] / tau_counts[cat] if tau_counts[cat] else None}
                        for cat in TAU_CATEGORIES for name in columns]
    if moments:
        for daughters in by_tau.values():
            for name, multiplicity in Counter(product_species(row) for row in daughters).items():
                squares[daughters[0]["category"], name] += multiplicity ** 2
        for row in composition_rows:
            mean = row["mean_per_tau"]
            numerator = squares[row["category"], row["species"]]
            variance = max(0.0, numerator / row["taus"] - mean ** 2) if row["taus"] else None
            deviation = math.sqrt(variance) if variance is not None else None
            row.update(sum_squared_multiplicity=numerator, variance_per_tau=variance, std_per_tau=deviation,
                       annotate=mean is not None and mean + deviation >= 1)
    inventory = []
    for row in taus:
        children = by_tau[(*event_key(row), row["tau_index"])]
        inventory.append({"tau_charge_e": row["tau_charge_e"],
                          "visible_charged": sum(child["charge_e"] != 0 for child in children),
                          "visible_photons": sum(child["pdg"] == 22 for child in children)})
    multiplicities = [{"tau_charge_e": charge, **row} for charge in CHARGES
                      for field in ("visible_charged", "visible_photons")
                      for row in discrete_table([child for child in inventory if child["tau_charge_e"] == charge], field, field)]
    require(sum(row["particles"] for row in composition_rows) == len(products), "Daughter composition does not close")
    return signed_rows, composition_rows, multiplicities


def binned_matches(rows, labels, bins):
    axes = (*AXES, "phi_rad") if "phi_rad" in bins else AXES
    edges = {axis: [*bins[axis], *([math.inf] if axis in ("p_gev", "energy_gev") else [])] for axis in axes}
    integrated, differential = matching_tables(
        rows, species_names=labels, bins_by_variable=edges, methods=ANCESTOR,
    )
    totals = {row["species"]: (row["denominator"], row["numerator"]) for row in integrated}
    grouped = defaultdict(Counter)
    for row in differential:
        grouped[row["species"], row["variable"]].update(
            denominator=row["denominator"], numerator=row["numerator"],
        )
    require(all((counts["denominator"], counts["numerator"]) == totals[name]
                for (name, _), counts in grouped.items()), "Origin matching bin populations differ")
    return differential


def origin_tables(config, truth, matches, taus, products):
    bins = {**config["bins"], "pt_gev": config["bins"]["p_gev"], "theta_deg": list(range(0, 181, 15))}
    phi = ("phi_rad",) if "phi_rad" in bins else ()
    focus = {pdg: name for name, codes in config["species"].items() for pdg in codes}
    daughter_groups = {name: [] for name in config["species"]}
    for row in products:
        if row["pdg"] in focus:
            daughter_groups[focus[row["pdg"]]].append(row)
    groups = {name: [] for name in ORIGIN_GROUPS}
    fine_counts = Counter()
    by_tau_origin = {(name, origin): [] for name in config["species"] for origin in ("Tau chain", "Non-tau")}
    for row in truth.values():
        if row["species"] in config["species"]:
            by_tau_origin[row["species"], "Tau chain" if row["tau_origin"] else "Non-tau"].append(row)
        if row["pdg"] == 22:
            groups["Inclusive"].append(row)
            groups[row["photon_origin_group"]].append(row)
            fine_counts[row["photon_origin"], row["photon_origin_group"]] += 1
    require(sum(len(groups[name]) for name in ORIGIN_GROUPS[1:]) == len(groups["Inclusive"]) ==
            sum(fine_counts.values()), "Photon origins do not partition the data")

    photon_matches, origin_matches = [], []
    for row in matches:
        parent = truth[(*event_key(row), row["truth_index"])]
        if row["pdg"] == 22:
            photon_matches.extend({**row, "species": label}
                                  for label in ("Inclusive", parent["photon_origin_group"]))
        if row["species"] in config["species"]:
            origin_matches.append({**row, "species": f'{row["species"]} · {"Tau chain" if parent["tau_origin"] else "Non-tau"}'})
    return {
        "terminal_tau_kinematics": spectra({"Terminal τ": taus}, bins, (*TAU_KINEMATICS, *phi)),
        "daughter_kinematics": spectra(daughter_groups, bins, (*TAU_KINEMATICS, *phi)),
        "truth_origin_kinematics": spectra({f"{name} · {origin}": rows for (name, origin), rows in by_tau_origin.items()},
                                          bins, ("p_gev", "costheta", *phi)),
        "truth_origin_matching": binned_matches(origin_matches, [f"{name} · {origin}" for name, origin in by_tau_origin], bins),
        "photon_origins": [
            {"origin": origin, "group": group, "count": count, "photon_denominator": len(groups["Inclusive"])}
            for (origin, group), count in sorted(fine_counts.items())
        ],
        "photon_origin_kinematics": spectra(groups, bins, ("energy_gev", "p_gev", "pt_gev", "costheta", *phi)),
        "photon_origin_matching": binned_matches(photon_matches, ORIGIN_GROUPS, bins),
    }, {group: len(rows) for group, rows in groups.items()}, dict(sorted(Counter(
        row["photon_origin"] for row in groups["Inclusive"]
    ).items()))


def residual_tables(config, responses, species):
    groups = {name: [] for name in dict.fromkeys(["All selected pairs", *species])}
    extended = "phi_rad" in config["bins"]
    residual_fields = dict(RESIDUALS)
    coordinates = [("p_gev", "truth_p"), ("costheta", "truth_costheta")]
    if extended:
        residual_fields.update(AZIMUTHAL_RESIDUAL)
        coordinates.append(("phi_rad", "truth_phi_rad"))
        for cohort in PHOTON_COHORTS[1:]:
            groups[cohort] = []
    for row in responses:
        groups["All selected pairs"].append(row)
        if row["species"] in groups:
            groups[row["species"]].append(row)
        if extended and row["photon_cohort"] is not None:
            groups[row["photon_cohort"]].append(row)

    def stats(values, threshold):
        if len(values) < threshold:
            return {"N": len(values), "median": None, "q16": None, "q84": None, "central68_halfwidth": None}
        q16, median, q84 = np.quantile(values, (.16, .5, .84))
        return {"N": len(values), "median": median, "q16": q16, "q84": q84, "central68_halfwidth": (q84 - q16) / 2}

    distributions, summaries, trends = [], [], []
    threshold = config["response"]["minimum_trend_pairs"]
    for axis, field in residual_fields.items():
        spec = config["response"][axis]
        edges = np.linspace(spec["min"], spec["max"], spec["bins"] + 1)
        for label, rows in groups.items():
            eligible = [row for row in rows if row[field] is not None]
            values = [row[field] for row in eligible]
            counts, _ = np.histogram(values, edges)
            under = sum(v < edges[0] for v in values)
            over = sum(v > edges[-1] for v in values)
            require(sum(counts) + under + over == len(values), "Residual flow does not close")
            summaries.append({"species": label, "variable": axis, **stats(values, 1)})
            if extended:
                summaries[-1].update(eligible_pairs=len(rows), undefined_residual=len(rows) - len(eligible),
                                     underflow=under, overflow=over)
            distributions.extend({"species": label, "variable": axis, "denominator": len(values),
                                  "low": low, "high": high, "count": int(count)}
                                 for low, high, count in zip(
                                     [-math.inf, *edges], [*edges, math.inf], [under, *counts, over], strict=True))

            for variable, truth_field in coordinates:
                edges_by_truth = config["bins"][variable]
                bins = defaultdict(list)
                undefined = []
                for row in eligible:
                    value = row[truth_field]
                    if value is None:
                        undefined.append(row[field])
                        continue
                    index = np.searchsorted(edges_by_truth, value, side="right") - 1
                    if variable == "costheta" and value == edges_by_truth[-1]:
                        index -= 1
                    bins[index].append(row[field])
                block = [{"species": label, "residual": axis, "axis": variable,
                          "low": low, "high": high, "min_trend_pairs": threshold, **stats(bins[i], threshold)}
                         for i, (low, high) in enumerate(zip(
                             edges_by_truth if variable == "p_gev" else edges_by_truth[:-1],
                             [*edges_by_truth[1:], math.inf] if variable == "p_gev" else edges_by_truth[1:],
                             strict=True,
                         ))]
                if variable == "phi_rad":
                    block.append({"species": label, "residual": axis, "axis": variable, "low": None, "high": None,
                                  "min_trend_pairs": threshold, **stats(undefined, threshold)})
                require(sum(row["N"] for row in block) == len(eligible), "Residual trend does not close")
                trends.extend(block)
    return {"residual_distributions": distributions, "residual_summary": summaries, "residual_trends": trends}


def v3_tables(config, truth, matches, taus, responses, pfos, inventory):
    matrix_tables, checks = pandora_matrices(matches, pfos, inventory, config["species"], type_label)
    pools = {label: [] for label in PHOTON_COHORTS}
    photon_matches = []
    for row in matches:
        if row["pdg"] == 22:
            particle = truth[(*event_key(row), row["truth_index"])]
            for name in (PHOTON_COHORTS[0], particle["photon_cohort"]):
                pools[name].append(particle)
                photon_matches.append({**row, "species": name})
    require(sum(len(pools[name]) for name in PHOTON_COHORTS[1:]) == len(pools[PHOTON_COHORTS[0]]),
            "Coarse photon cohorts overlap or omit truth")
    response_groups = {label: [] for label in PHOTON_COHORTS}
    for row in responses:
        if row["photon_cohort"] is not None:
            response_groups[PHOTON_COHORTS[0]].append(row["energy_ratio"])
            response_groups[row["photon_cohort"]].append(row["energy_ratio"])
    require(sum(len(response_groups[label]) for label in PHOTON_COHORTS[1:]) ==
            len(response_groups[PHOTON_COHORTS[0]]), "Coarse photon response cohorts do not close")
    spec = config["response"]["photon_ratio"]
    edges = np.linspace(spec["min"], spec["max"], spec["bins"] + 1)
    response = []
    for label, values in response_groups.items():
        counts, _ = np.histogram(values, edges)
        under, over = sum(v < edges[0] for v in values), sum(v > edges[-1] for v in values)
        require(sum(counts) + under + over == len(values), "Photon response flow does not close")
        response.extend({"group": label, "low": low, "high": high, "count": int(n), "denominator": len(values)}
                        for low, high, n in zip([-math.inf, *edges], [*edges, math.inf],
                                                [under, *counts, over], strict=True))

    kaon_categories = {(False, False): "No kaon", (True, False): "Charged kaon only",
                       (False, True): "Neutral kaon only", (True, True): "Both charged and neutral kaons"}
    kaons = []
    for charge in CHARGES:
        selected = [row for row in taus if row["tau_charge_e"] == charge]
        counts = Counter((row["charged_kaon_in_tree"], row["neutral_kaon_in_tree"]) for row in selected)
        require(sum(counts.values()) == len(selected), "Exclusive kaon flags do not partition terminal taus")
        kaons.extend({"tau_charge_e": charge, "category": name, **fraction(counts[flag], len(selected))}
                     for flag, name in kaon_categories.items())
    bins = {**config["bins"], "pt_gev": config["bins"]["p_gev"]}
    checks["photon_truth_cohorts"] = {key: len(rows) for key, rows in pools.items()}
    checks["photon_response_cohorts"] = {key: len(rows) for key, rows in response_groups.items()}
    return {**matrix_tables, "tau_kaons_exclusive": kaons,
            "photon_cohort_kinematics": spectra(pools, bins, ("p_gev", "energy_gev", "pt_gev", "costheta", "phi_rad")),
            "photon_cohort_matching": binned_matches(photon_matches, PHOTON_COHORTS, bins),
            "photon_cohort_response": response}, checks


def selection_tables(config, cuts, events, matches, taus, responses, inventory):
    truth = {key: row.copy() for key, row in inventory.truth.items() if accepted(row, cuts)}
    pfos = [row for row in inventory.pfos.values() if accepted(row, cuts)]
    tau_population = [row for row in taus if accepted(row, cuts)]
    products = [row for row in inventory.tau_products if accepted(row, cuts)]
    matches = [row.copy() for row in matches if (*event_key(row), row["truth_index"]) in truth]
    responses = [{**row, "species": next((label for label, pdgs in config["species"].items()
                                         if inventory.truth[(*event_key(row), row["truth_index"])]["pdg"] in pdgs),
                                        "Outside catalogue")}
                 for row in responses if (*event_key(row), row["truth_index"]) in truth]
    event_counts = selected_events(events, truth, pfos)
    view = SimpleNamespace(truth=truth, pfos=inventory.pfos, tau_products=products)
    tables, pairs = prepare_tables(config, event_counts, matches, tau_population, responses, view,
                                   ancestor_only=True, pfo_population=pfos)
    tables.pop("tau_topology_summary")
    extended = "phi_rad" in config["bins"]
    signed, composition, daughter_mult = daughter_tables(taus, products, moments=extended)
    tables["tau_visible_products_by_pdg"] = signed
    tables["tau_daughter_species"] = composition
    tables["tau_multiplicities"] = [row for row in tables["tau_multiplicities"] if row["group"] == "pi0_in_topology"] + daughter_mult
    types = {row["pfo_type_pdg"] for row in tables["paired_truth_pfo_type"]}
    tables["pfo_abs_type"] = count_categories(pfos, lambda row: type_label(row["pdg"]), [])
    tables["pfo_abs_charge"] = count_categories(pfos, lambda row: abs(row["charge_e"]), [])
    observed = {type_label(row["pdg"]) for row in truth.values()}
    tables["truth_abs_species"] = count_categories(truth.values(), lambda row: type_label(row["pdg"]),
                                                   [*config["species"], *sorted(observed)])
    for row in tables["paired_truth_pfo_type"]:
        row["pfo_type"] = type_label(row["pfo_type_pdg"])
    purity = Counter()
    for row in pfos:
        code = abs(row["pdg"])
        ancestor = row["ancestor_truth_pdg"]
        state = "Unresolved" if ancestor is None else (
            "Same absolute PDG" if abs(ancestor) == code else "Different selected MC species")
        purity[code, state] += 1
    reco_counts = Counter(abs(row["pdg"]) for row in pfos)
    tables["pfo_type_composition"] = [
        {"pfo_type": type_label(code), "pfo_abs_pdg": code, "outcome": state,
         **fraction(purity[code, state], count)}
        for code, count in sorted(reco_counts.items())
        for state in ("Same absolute PDG", "Different selected MC species", "Unresolved")
    ]
    extra, photon_groups, fine = origin_tables(config, truth, matches, tau_population, products)
    tables.update(extra, **residual_tables(config, responses, config["species"]))
    if extended:
        added, v3_checks = v3_tables(config, truth, matches, tau_population, responses, pfos, inventory)
        tables.update(added)
        tables["matching_nonaccepted"] = [
            {"species": row["species"], "denominator": row["denominator"],
             "numerator": row["denominator"] - row["numerator"], **complement(row)}
            for row in tables["matching_integrated"]
        ]

    expected = Counter((row["species"], abs(row["pfo_type_pdg"])) for row in pairs)
    for name in config["species"]:
        block = [row for row in tables["paired_truth_pfo_type"] if row["species"] == name]
        require(all(row["numerator"] == expected[name, row["pfo_type_pdg"]] for row in block)
                and sum(row["numerator"] for row in block) == sum(
                    expected[name, code] for code in types)
                and all(row["denominator"] == sum(expected[name, code] for code in types) for row in block),
                f"Combined-sign matrix does not close for {name}")
    require(sum(row["count"] for row in tables["truth_abs_species"]) == len(truth) ==
            sum(row["count"] for row in tables["truth_signed_pdg"]), "Merged truth counts do not close")
    require(sum(row["count"] for row in tables["pfo_abs_type"]) == len(pfos) ==
            sum(row["count"] for row in tables["pfo_signed_type"]), "Merged PFO counts do not close")
    require(all(row["method"] == "L_ancestor" for row in matches), "Unexpected matching method")
    require(len(matches) == len(truth) and sum(row["numerator"] for row in tables["tau_categories"]) == len(tau_population),
            "Selection totals do not close")
    require(len(event_counts) == len(events) and sum(row["pfos"] for row in event_counts) == len(pfos),
            "Event selection counts do not close")
    require({(*event_key(row), row["tau_index"]): row["category"] for row in taus}.items() >=
            {(*event_key(row), row["tau_index"]): row["category"] for row in products}.items(),
            "Daughter filter changed a generator topology")
    for table in tables.values():
        for row in table:
            if "denominator" in row and "fraction" in row and not row["denominator"]:
                require(row["fraction"] is None, "An empty denominator has a reported fraction")

    counts = {"events": len(events), "events_without_selected_pfos": sum(row["pfos"] == 0 for row in event_counts),
              "truth_particles": len(truth), "standalone_pfos": len(pfos), "terminal_taus": len(tau_population),
              "daughter_parent_taus": len(taus), "stable_tau_daughters": len(products),
              "type_pairs": len(pairs), "response_pairs": len(responses),
              "type_pairs_with_pfo_outside_standalone_cut": sum(
                  not accepted(inventory.pfos[(*event_key(row), row["pfo_index"])], cuts) for row in pairs),
              "response_pairs_with_pfo_outside_standalone_cut": sum(
                  not accepted(inventory.pfos[(*event_key(row), row["pfo_index"])], cuts) for row in responses),
              "photon_groups": photon_groups, "photon_origin_v1": fine}
    if extended:
        counts["v3_checks"] = v3_checks
    return tables, counts, matches, responses, pairs


def run_refinement(config, manifest, receipt, manifest_path, receipt_path, config_path, out):
    from modules.fcc_performance_refinement_plots import render_refinement, write_documents

    selections = selection_specs(config)
    v4 = config["schema_version"] == "fcc_performance_catalogue_v4"
    for name, codes in config["species"].items():
        require(name == type_label(codes[0]) and all(type_label(code) == name for code in codes) and
                (codes == [22] or len(codes) == 2 and codes[0] == -codes[1]),
                f"Specify charge conjugates in one physical species for {name}")
    origin = config["photon_origin"]
    require(origin["definition"] == PHOTON_ORIGIN_VERSION, "Unsupported photon-origin definition")
    energy = origin["beam_energy_gev"]
    require(energy is None or math.isfinite(energy) and energy > 0, "Invalid photon beam energy")
    extended = "phi_rad" in config["bins"]
    for name in (RESIDUALS | AZIMUTHAL_RESIDUAL if extended else RESIDUALS):
        spec = config["response"][name]
        require(math.isfinite(spec["min"]) and math.isfinite(spec["max"]) and spec["min"] < spec["max"]
                and type(spec["bins"]) is int and spec["bins"] > 0, f"Invalid residual display window for {name}")
    out.mkdir(parents=True)
    inventory = RefinementInventory(energy, with_phi=extended)
    events, matches, taus, raw_responses, _, _, _ = collect(
        manifest, receipt, manifest_path.parent, observer=inventory, ancestor_only=True,
    )
    responses = [row for row in raw_responses if all(
        row[field] is not None and math.isfinite(row[field]) for field in
        ("p_ratio", "energy_ratio", "truth_p", "truth_energy", "truth_costheta", *RESIDUALS.values())
    )]
    if extended:
        for truth in inventory.truth.values():
            truth["photon_cohort"] = PHOTON_COHORTS[1 if truth["tau_origin"] else 2] if truth["pdg"] == 22 else None
        for row in responses:
            mc = inventory.truth[(*event_key(row), row["truth_index"])]
            pfo = inventory.pfos[(*event_key(row), row["pfo_index"])]
            row.update(truth_phi_rad=mc["phi_rad"], reco_phi_rad=pfo["phi_rad"],
                       dphi_mrad=signed_delta_phi_mrad(pfo["phi_rad"], mc["phi_rad"]),
                       photon_cohort=mc["photon_cohort"], photon_origin=mc["photon_origin"])
    (out / "tables").mkdir()
    (out / "plots").mkdir()
    validation = {"status": "PASS", "matching_method": "L_ancestor",
                  "photon_origin_definition": origin, "selections": {},
                  "nonfinite_response_pairs_excluded": len(raw_responses) - len(responses)}
    if v4:
        validation["angular_bins"] = {axis: len(config["bins"][axis]) - 1 for axis in ("costheta", "phi_rad")}
    for slug, cuts, caption in selections:
        tables, counts, selected_matches, selected_response, pairs = selection_tables(
            config, cuts, events, matches, taus, responses, inventory,
        )
        # Only one keyed underlying dataset is needed. Every selection has independent summary tables.
        if not cuts:
            validation["unfiltered"] = validate_scope(
                manifest, receipt, events, selected_matches, taus, selected_response, inventory, tables, pairs,
                ancestor_only=True,
            )
            data = {"events": events, "selected_mc": list(inventory.truth.values()),
                    "pandora_pfos": list(inventory.pfos.values()), "truth_matching": selected_matches,
                    "terminal_taus": taus, "tau_visible_products": inventory.tau_products,
                    "exclusive_response": selected_response, "exclusive_type_pairs": pairs}
        else:
            data = {}
        scratch = out / slug
        scratch.mkdir()
        write_outputs(scratch, tables, data)
        (scratch / "tables").rename(out / "tables" / slug)
        if data:
            (scratch / "data").rename(out / "data")
        else:
            (scratch / "data").rmdir()
        scratch.rmdir()
        counts["thresholds"] = cuts
        counts["figures"] = render_refinement(out / "plots" / slug, manifest["sample"], caption, tables,
                                              extended=extended, v4=v4)
        validation["selections"][slug] = counts
        print(f"{slug}: {counts['truth_particles']:,} MC particles, {counts['standalone_pfos']:,} PFOs, "
              f"{len(counts['figures'])} figures", flush=True)

    (out / "CONFIG.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    provenance = {"manifest": str(manifest_path), "manifest_sha256": digest(manifest_path),
                  "interface_receipt": str(receipt_path), "interface_sha256": digest(receipt_path),
                  "input_config_sha256": digest(config_path), "effective_config_sha256": digest(out / "CONFIG.yaml"),
                  "sample": manifest["sample"], "campaign_id": manifest["campaign_id"],
                  "software": manifest["software"], "detector": manifest["detector"],
                  "reconstruction": manifest["reconstruction"],
                  "tausfccee_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                  "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa.__version__},
                  "analysis_code_sha256": {name: digest(REPO / name) for name in (
                      "scripts/analysis/run_phase2b_catalogue.py", "scripts/analysis/run_phase2a_performance.py",
                      "scripts/analysis/run_phase2b_refinement.py", "modules/fcc_performance_refinement_plots.py",
                      "modules/fcc_performance_catalogue_plots.py", "modules/fcc_truth_definitions.py",
                      *(("modules/fcc_catalogue_v3.py",) if extended else ()),
                  )}}
    for name, payload in (("OUTPUT_VALIDATION", validation), ("PROVENANCE", provenance)):
        (out / f"{name}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_documents(out, provenance, validation, selections, extended=extended, v4=v4)
