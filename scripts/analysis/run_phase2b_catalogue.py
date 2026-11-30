#!/usr/bin/env python3
"""Build an inventory and plot catalogue from a validated canonical V2 campaign."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.analysis.run_phase2a_performance import (  # noqa: E402
    KEY_FIELDS, METHODS, collect, digest, fraction,
    kine_particle, load_product_manifest, matching_tables, quantile_summary, require,
)
from modules.fcc_performance_catalogue_plots import write_plots_and_docs  # noqa: E402
from modules.fcc_workflow_interface import load_interface_receipt  # noqa: E402

AXES = ("p_gev", "energy_gev", "costheta")
TAU_CATEGORIES = (
    "electron_leptonic", "muon_leptonic", "hadronic_1prong_no_pi0",
    "hadronic_1prong_one_pi0", "hadronic_1prong_multiple_pi0",
    "hadronic_3prong_no_pi0", "hadronic_3prong_with_pi0", "other_hadronic",
    "other_or_unresolved",
)
CHARGES = (-1, 1)
KAON_FLAGS = ("charged_kaon_in_tree", "neutral_kaon_in_tree", "any_kaon_in_tree")
OUTCOMES = ("single PFO", "ranked multiple PFOs", "ambiguous tie", "no assigned PFO")


def event_key(row):
    return tuple(row[field] for field in KEY_FIELDS)


def load_config(path):
    config = yaml.safe_load(path.read_text())
    version = config["schema_version"]
    v4 = version == "fcc_performance_catalogue_v4"
    require(version in ("fcc_performance_catalogue_v1", "fcc_performance_catalogue_v2",
                        "fcc_performance_catalogue_v3", "fcc_performance_catalogue_v4"),
            "Unsupported catalogue configuration")
    require(config["species"] and all(config["species"].values()), "Configure at least one species with signed PDGs")
    pdgs = [pdg for ids in config["species"].values() for pdg in ids]
    require(all(type(pdg) is int for pdg in pdgs) and len(set(pdgs)) == len(pdgs),
            "Configured signed PDGs must be unique integers")
    for axis in AXES:
        edges = config["bins"][axis]
        require(len(edges) >= 2 and all(math.isfinite(edge) for edge in edges) and
                all(left < right for left, right in zip(edges, edges[1:])), f"Invalid increasing edges for {axis}")
        if axis == "costheta":
            covers_range = edges[0] <= -1 and edges[-1] >= 1 if v4 else (edges[0], edges[-1]) == (-1, 1)
            require(covers_range, "cos(theta) binning must cover [-1, 1]")
        else:
            require(edges[0] == 0, f"Invalid lower edge for {axis}")
    require(type(config["response"]["minimum_trend_pairs"]) is int and config["response"]["minimum_trend_pairs"] >= 1,
            "Response trend minimum must be positive")
    for name in ("charged_ratio", "photon_ratio"):
        spec = config["response"][name]
        require(0 <= spec["min"] < spec["max"] and math.isfinite(spec["max"]) and
                type(spec["bins"]) is int and spec["bins"] >= 1, f"Invalid display bins for {name}")
    if v4 or version == "fcc_performance_catalogue_v3":
        phi = config["bins"]["phi_rad"]
        require(len(phi) >= 2 and phi[0] == -math.pi and phi[-1] == math.pi
                and all(left < right for left, right in zip(phi, phi[1:])),
                "Phi bins must increase from -pi to +pi")
    return config


def particle_values(particle):
    kine = kine_particle(particle)
    charge = float(particle.getCharge())
    require(all(math.isfinite(v) for v in (*kine.values(), charge)), "Nonfinite MC or PFO kinematics")
    return {"pdg": int(particle.getPDG()), "charge_e": charge, "p_gev": kine["p"],
            "energy_gev": kine["energy"], "costheta": kine["costheta"] if kine["p"] > 0 else None}


def split_tau_category(category, pi0):
    if category == "hadronic_1prong_with_pi0":
        require(pi0 > 0, "An explicit pi0 is required for this tau category")
        return "hadronic_1prong_one_pi0" if pi0 == 1 else "hadronic_1prong_multiple_pi0"
    require(category in TAU_CATEGORIES, f"Unknown tau category {category}")
    return category


class CatalogueInventory:
    """Capture additional V2 observables without changing the Phase 2A selections."""

    def __init__(self):
        self.truth = {}
        self.pfos = {}
        self.tau_products = []

    def event(self, event, mc, selected, pfos, assignments, positive_raw):
        key = event_key(event)
        # Detect generator records that mark a mother and its daughters final.
        for index in sorted(selected):
            particle = mc[index]
            daughters = list(particle.getDaughters())
            pending = [child for child in daughters if not child.isCreatedInSimulation()]
            seen = set()
            while pending:
                child = pending.pop()
                child_index = int(child.getObjectID().index)
                require(child_index not in selected,
                        f"Selected status-1 mother and descendant in {key}, MC {index} and {child_index}")
                if child_index not in seen:
                    seen.add(child_index)
                    pending.extend(obj for obj in child.getDaughters() if not obj.isCreatedInSimulation())
            identity = (*key, index)
            require(identity not in self.truth, f"Duplicate MC identity {identity}")
            self.truth[identity] = {**event, "truth_index": index, **particle_values(particle)}
        for index, pfo in enumerate(pfos):
            direct, ancestor = assignments[index]
            pfo_id = (*key, index)
            require(pfo_id not in self.pfos, f"Duplicate PFO identity {pfo_id}")
            self.pfos[pfo_id] = {
                **event, "pfo_index": index, **particle_values(pfo),
                "direct_status": direct["truthlink_status"], "ancestor_status": ancestor["ancestor_status"],
                "positive_mc_contributors": len(positive_raw.get(index, ())),
            }

    def decay(self, row, mc, exclusive_visible, descendants):
        row["phase2a_category"] = row["category"]
        row["category"] = split_tau_category(row["category"], row["pi0_in_topology"])
        row["tau_charge_e"] = -1 if row["tau_pdg"] == 15 else 1
        abs_pdgs = {abs(int(mc[i].getPDG())) for i in descendants}
        row["charged_kaon_in_tree"] = 321 in abs_pdgs
        row["neutral_kaon_in_tree"] = bool(abs_pdgs & {130, 310, 311})
        row["any_kaon_in_tree"] = bool(row["has_kaon_in_tree"])
        products = [{**{field: row[field] for field in KEY_FIELDS}, "tau_index": row["tau_index"],
                     "tau_charge_e": row["tau_charge_e"], "category": row["category"],
                     "truth_index": i, "pdg": int(mc[i].getPDG()), "charge_e": float(mc[i].getCharge())}
                    for i in sorted(exclusive_visible)]
        row["visible_charged"] = sum(product["charge_e"] != 0 for product in products)
        row["visible_photons"] = sum(product["pdg"] == 22 for product in products)
        self.tau_products.extend(products)


def binned_rows(values, edges, *, overflow=True):
    """Count regular bins plus explicit overflow. Undefined angles are separate."""
    values = list(values)
    defined = [value for value in values if value is not None]
    require(all(math.isfinite(value) and value >= edges[0] for value in defined), "Invalid value or histogram underflow")
    counts, _ = np.histogram(defined, bins=[*edges, math.inf] if overflow else edges)
    require(sum(counts) == len(defined), "Histogram flow mismatch")
    rows = [{"bin": i, "low": low, "high": high, "count": int(n)}
            for i, (low, high, n) in enumerate(zip(edges[:-1], edges[1:], counts[:len(edges) - 1], strict=True))]
    if overflow:
        rows.append({"bin": "overflow", "low": edges[-1], "high": math.inf, "count": int(counts[-1])})
    rows.append({"bin": "undefined", "low": None, "high": None, "count": len(values) - len(defined)})
    return rows


def spectra(groups, bins_by_variable, axes=AXES):
    return [{"group": group, "variable": axis, "denominator": len(rows), **binned}
            for group, rows in groups.items() for axis in axes
            for binned in binned_rows((row[axis] for row in rows), bins_by_variable[axis],
                                      overflow=axis not in ("costheta", "theta_deg", "phi_rad"))]


def outcome_class(row):
    if row["outcome"] == "association_unmatched":
        return "no assigned PFO"
    if row["outcome"] == "ambiguous_multiple_pfo":
        return "ambiguous tie"
    return "single PFO" if row["pfo_multiplicity"] == 1 else "ranked multiple PFOs"


def exclusive_type_pairs(matches, inventory):
    pairs, seen = [], set()
    for row in matches:
        if row["method"] != "L_ancestor" or row["pfo_multiplicity"] != 1:
            continue
        pfo_key = (*event_key(row), row["representative_pfo_index"])
        require(pfo_key not in seen, f"Repeated PFO in exclusive type cross-tab {pfo_key}")
        seen.add(pfo_key)
        pairs.append({**{field: row[field] for field in KEY_FIELDS}, "truth_index": row["truth_index"],
                      "truth_pdg": row["pdg"], "species": row["species"],
                      "pfo_index": pfo_key[-1], "pfo_type_pdg": inventory.pfos[pfo_key]["pdg"]})
    return pairs


def response_trends(responses, bins, minimum):
    for group, scale, ratio in (("charged", "p_gev", "p_ratio"), ("photon", "energy_gev", "energy_ratio")):
        for axis in (scale, "costheta"):
            truth_field = {"p_gev": "truth_p", "energy_gev": "truth_energy", "costheta": "truth_costheta"}[axis]
            edges = bins[axis]
            sub = [row for row in responses if row["charge_class"] == group]
            require(all(row[truth_field] >= edges[0] and
                        (axis != "costheta" or row[truth_field] <= edges[-1]) for row in sub),
                    f"Out-of-range response trend axis {axis}")
            slots = defaultdict(list)
            for row in sub:
                value = row[truth_field]
                index = np.searchsorted(edges, value, side="right") - 1
                if axis == "costheta" and value == edges[-1]:
                    index -= 1
                slots[index].append(row[ratio])
            for i in range(len(edges) - (axis == "costheta")):
                low, high = edges[i], edges[i + 1] if i + 1 < len(edges) else math.inf
                values = slots[i]
                stats = quantile_summary(values) if len(values) >= minimum else {
                    "N": len(values), "median": None, "q16": None, "q84": None, "central68_halfwidth": None,
                }
                yield {"group": group, "axis": axis, "ratio": ratio, "low": low, "high": high,
                       "min_trend_pairs": minimum, **stats}


def rows_by_label(rows, field, labels):
    groups = {label: [] for label in labels}
    for row in rows:
        label = row[field]
        if label in groups:
            groups[label].append(row)
    return groups


def signed_inventory(rows, configured_pdgs):
    counts = Counter(row["pdg"] for row in rows)
    return [{"pdg": pdg, "count": counts[pdg], "denominator": len(rows)}
            for pdg in sorted(counts.keys() | set(configured_pdgs))]


def discrete_table(rows, field, group, minimum=0):
    counts = Counter(row[field] for row in rows)
    return [{"group": group, "value": value, "count": counts[value], "denominator": len(rows)}
            for value in range(minimum, max(counts.keys(), default=minimum) + 1)]


def prepare_tables(config, events, matches, taus, responses, inventory, *, ancestor_only=False, pfo_population=None):
    methods = ("L_ancestor",) if ancestor_only else METHODS
    selected_labels = config["species"]
    species_from_pdg = {pdg: name for name, pdgs in selected_labels.items() for pdg in pdgs}
    mc = list(inventory.truth.values())
    pfos = list(inventory.pfos.values()) if pfo_population is None else pfo_population
    for row in mc:
        row["species"] = species_from_pdg.get(row["pdg"], "outside catalogue")
    for row in matches:
        detail = inventory.truth[(*event_key(row), row["truth_index"])]
        row.update(energy_gev=detail["energy_gev"], species=detail["species"])
        if "phi_rad" in detail:
            row["phi_rad"] = detail["phi_rad"]

    bins = config["bins"]
    axes = (*AXES, "phi_rad") if "phi_rad" in bins else AXES
    matching_bins = {axis: list(bins[axis]) + ([math.inf] if axis in ("p_gev", "energy_gev") else []) for axis in axes}
    matching, matching_bins_table = matching_tables(
        matches, species_names=selected_labels, bins_by_variable=matching_bins, methods=methods,
    )
    truth_groups = rows_by_label(mc, "species", selected_labels)
    pfo_groups = {"all": pfos, "charged": [row for row in pfos if row["charge_e"] != 0],
                  "neutral": [row for row in pfos if row["charge_e"] == 0]}
    outcomes = Counter((row["method"], row["species"], outcome_class(row)) for row in matches)
    truth_outcomes = [{"method": method, "species": name, "outcome": outcome,
                       **fraction(outcomes[method, name, outcome], len(group))}
                      for method in methods for name, group in truth_groups.items() for outcome in OUTCOMES]
    status_rows = []
    for method in methods:
        field = "ancestor_status" if method == "L_ancestor" else "direct_status"
        status_rows.extend({"method": method, "status": status, **fraction(n, len(pfos))}
                           for status, n in sorted(Counter(row[field] for row in pfos).items()))

    pairs = exclusive_type_pairs(matches, inventory)
    type_code = abs if ancestor_only else int
    pair_counts = Counter((row["species"], type_code(row["pfo_type_pdg"])) for row in pairs)
    pair_totals = Counter(row["species"] for row in pairs)
    # A truth-selected pair can have a PFO outside the standalone PFO cut.
    pfo_types = sorted({type_code(row["pdg"]) for row in pfos} |
                       {type_code(row["pfo_type_pdg"]) for row in pairs})
    cross_tab = [{"species": name, "pfo_type_pdg": pdg, **fraction(pair_counts[name, pdg], pair_totals[name])}
                 for name in selected_labels for pdg in pfo_types]

    tau_groups = rows_by_label(taus, "tau_charge_e", CHARGES)
    tau_cat = [{"tau_charge_e": charge, "category": category,
                **fraction(sum(row["category"] == category for row in group), len(group))}
               for charge, group in tau_groups.items() for category in TAU_CATEGORIES]
    tau_mult = [{"tau_charge_e": charge, **row}
                for charge, group in tau_groups.items()
                for field in ("visible_charged", "pi0_in_topology", "visible_photons")
                for row in discrete_table(group, field, field)]
    kaons = [{"tau_charge_e": charge, "classification": flag,
              **fraction(sum(row[flag] for row in group), len(group))}
             for charge, group in tau_groups.items() for flag in KAON_FLAGS]
    tau_product_counts = Counter((row["tau_charge_e"], row["category"], row["pdg"])
                                 for row in inventory.tau_products)
    tau_totals = Counter((row["tau_charge_e"], row["category"]) for row in taus)
    product_pdgs = sorted({row["pdg"] for row in inventory.tau_products} | species_from_pdg.keys())
    tau_pdgs = [{"tau_charge_e": charge, "category": category, "pdg": pdg,
                 "particles": tau_product_counts[charge, category, pdg], "taus": tau_totals[charge, category],
                 "mean_per_tau": tau_product_counts[charge, category, pdg] / tau_totals[charge, category]
                 if tau_totals[charge, category] else None}
                for charge in CHARGES for category in TAU_CATEGORIES for pdg in product_pdgs]
    topology_summary = []
    for row in tau_cat:
        charge, name, n = row["tau_charge_e"], row["category"], row["numerator"]
        group = [tau for tau in tau_groups[charge] if tau["category"] == name]
        topology_summary.append({"tau_charge_e": charge, "category": name, "taus": n,
                                 **{f"mean_{field}": sum(tau[field] for tau in group) / n if n else None
                                    for field in ("visible_charged", "visible_photons", "pi0_in_topology",
                                                  "exclusive_selected_truth", "linked_pfos")}})
    response_hist = []
    for name, field in (("charged", "p_ratio"), ("photon", "energy_ratio")):
        spec = config["response"][name + "_ratio"]
        edges = np.linspace(spec["min"], spec["max"], spec["bins"] + 1)
        values = [row[field] for row in responses if row["charge_class"] == name]
        central, _ = np.histogram(values, bins=edges)
        under, over = sum(v < edges[0] for v in values), sum(v > edges[-1] for v in values)
        require(sum(central) + under + over == len(values), f"Invalid response histogram for {name}")
        response_hist.extend({"group": name, "ratio": field, "denominator": len(values),
                              "bin": i, "low": low, "high": high, "count": int(n)}
                             for i, (low, high, n) in enumerate(zip(
                                 [-math.inf, *edges], [*edges, math.inf], [under, *central, over], strict=True), -1))
    tables = {
        "truth_signed_pdg": signed_inventory(mc, species_from_pdg),
        "truth_species": [{"species": name, "count": len(group), "denominator": len(mc)}
                          for name, group in truth_groups.items()],
        "event_multiplicities": [row for field in ("mc_visible", "pfos", "charged_pfos", "neutral_pfos")
                                 for row in discrete_table(events, field, field)],
        "truth_kinematics": spectra(truth_groups, bins, axes),
        "pfo_signed_type": signed_inventory(pfos, ()),
        "pfo_charge": [{"charge_e": q, "count": n, "denominator": len(pfos)}
                       for q, n in sorted(Counter(row["charge_e"] for row in pfos).items())],
        "pfo_kinematics": spectra(pfo_groups, bins, axes),
        "matching_integrated": matching, "matching_differential": matching_bins_table,
        "truth_match_outcomes": truth_outcomes, "pfo_link_status": status_rows,
        "pfo_positive_mc_contributors": discrete_table(pfos, "positive_mc_contributors", "all PFOs"),
        "exclusive_response_distributions": response_hist,
        "exclusive_response_trends": list(response_trends(responses, bins, config["response"]["minimum_trend_pairs"])),
        "tau_categories": tau_cat, "tau_multiplicities": tau_mult, "tau_kaons": kaons,
        "tau_visible_products_by_pdg": tau_pdgs, "tau_topology_summary": topology_summary,
        "paired_truth_pfo_type": cross_tab,
    }
    return tables, pairs


def validate_scope(manifest, receipt, events, matches, taus, responses, inventory, tables, type_pairs, *, ancestor_only=False):
    names = {entry["source_file_id"]: entry["event_count"] for entry in manifest["products"]}
    event_ids = {event_key(row): row["pfos"] for row in events}
    require(len(event_ids) == len(events) == receipt["event_keys"], "Event identity mismatch")
    require(Counter(key[1] for key in event_ids) == names, "Source event totals differ from manifest")
    empty = sorted(key for key, count in event_ids.items() if count == 0)
    require(empty == sorted(map(tuple, receipt["zero_pfo_event_keys"])), "Empty-event identity mismatch")
    pfo_counts = Counter(key[:3] for key in inventory.pfos)
    require(len(inventory.pfos) == receipt["pfo_keys"] and all(pfo_counts[key] == n for key, n in event_ids.items()),
            "PFO identities differ from the validated REC inventory")
    require(Counter(key[1] for key in inventory.pfos) ==
            {source: row["pfos"] for source, row in receipt["sources"].items()}, "Source PFO totals differ")
    require(sum(row["mc_visible"] for row in events) == len(inventory.truth), "Truth population differs from event totals")

    accepted_ancestor = {}
    for method in (("L_ancestor",) if ancestor_only else METHODS):
        block = [row for row in matches if row["method"] == method]
        truth_keys = {(*event_key(row), row["truth_index"]) for row in block}
        require(len(truth_keys) == len(block) and truth_keys == inventory.truth.keys(), f"Invalid truth scope for {method}")
        accepted_pfos = set()
        for row in block:
            if row["outcome"] != "associated_unique":
                continue
            pfo_key = (*event_key(row), row["representative_pfo_index"])
            require(pfo_key in inventory.pfos and pfo_key not in accepted_pfos, f"Duplicate or missing representative {pfo_key}")
            accepted_pfos.add(pfo_key)
            if method == "L_ancestor" and row["pfo_multiplicity"] == 1:
                accepted_ancestor[pfo_key] = row["truth_index"]
    require(len(type_pairs) == len(accepted_ancestor) and
            all(accepted_ancestor[(*event_key(row), row["pfo_index"])] == row["truth_index"] for row in type_pairs),
            "Exclusive type-table pairs differ from L_ancestor singletons")
    response_keys = {(*event_key(row), row["pfo_index"]) for row in responses}
    require(len(response_keys) == len(responses), "Duplicate exclusive response PFO")
    require(all(accepted_ancestor[(*event_key(row), row["pfo_index"])] == row["truth_index"] for row in responses),
            "Response pair is outside exclusive L_ancestor pairs")

    tau_keys = {(*event_key(row), row["tau_index"]) for row in taus}
    product_keys = {(*event_key(row), row["truth_index"]) for row in inventory.tau_products}
    require(len(tau_keys) == len(taus) and all(key[:3] in event_ids for key in tau_keys), "Invalid terminal tau identities")
    require(product_keys <= inventory.truth.keys() and len(product_keys) == len(inventory.tau_products),
            "Duplicate or missing selected tau daughter")
    require(len(inventory.tau_products) == sum(row["exclusive_selected_truth"] for row in taus) and
            sum(row["numerator"] for row in tables["tau_categories"]) == len(taus), "Tau counts do not partition")
    require(all((*event_key(row), row["tau_index"]) in tau_keys for row in inventory.tau_products), "Orphan tau daughter")

    integrated = {(row["method"], row["species"]): (row["denominator"], row["numerator"])
                  for row in tables["matching_integrated"]}
    for method, name in integrated:
        outcomes = [row for row in tables["truth_match_outcomes"] if (row["method"], row["species"]) == (method, name)]
        require(sum(row["numerator"] for row in outcomes) == integrated[method, name][0] and
                sum(row["numerator"] for row in outcomes if row["outcome"] in OUTCOMES[:2]) == integrated[method, name][1],
                "Match outcome categories do not partition a selected species")
        for axis in AXES:
            block = [row for row in tables["matching_differential"]
                     if (row["method"], row["species"], row["variable"]) == (method, name, axis)]
            n, k = (sum(row[field] for row in block) for field in ("denominator", "numerator"))
            require((n, k) == integrated[method, name], f"Binned matching totals for {method}, {name}, {axis}")
            require(all(row["fraction"] is None and row["low68"] is None and row["high68"] is None
                        for row in block if not row["denominator"]), "An empty bin has a reported fraction")
    for field in ("mc_visible", "pfos", "charged_pfos", "neutral_pfos"):
        require(sum(row["count"] for row in tables["event_multiplicities"] if row["group"] == field) == len(events),
                f"Event histogram totals for {field}")
    for group in ("charged", "photon"):
        n = sum(row["charge_class"] == group for row in responses)
        for axis in {row["axis"] for row in tables["exclusive_response_trends"] if row["group"] == group}:
            require(sum(row["N"] for row in tables["exclusive_response_trends"]
                        if row["group"] == group and row["axis"] == axis) == n, "Response trend populations differ")

    return {"status": "PASS", "events": len(event_ids), "pfos": len(inventory.pfos),
            "zero_pfo_event_keys": empty, "source_events": names,
            "source_pfos": {source: row["pfos"] for source, row in receipt["sources"].items()},
            "truth_particles": len(inventory.truth), "terminal_taus": len(tau_keys),
            "terminal_taus_by_charge": dict(sorted(Counter(row["tau_charge_e"] for row in taus).items())),
            "exclusive_selected_tau_products": len(product_keys), "exclusive_response_pairs": len(response_keys),
            "exclusive_type_pairs": len(type_pairs),
            "empty_configured_species": [row["species"] for row in tables["truth_species"] if not row["count"]],
            "empty_differential_matching_bins": sum(not row["denominator"] for row in tables["matching_differential"]),
            "checks": ["unique validated event and PFO keys", "source counts and zero-PFO events",
                       "signed tau population and unique tau daughters", "exclusive PFO uniqueness",
                       "histogram denominators and numerator accounting", "undefined empty matching bins"]}


def write_outputs(output, tables, datasets):
    (output / "tables").mkdir()
    for name, rows in tables.items():
        with (output / "tables" / f"{name}.csv").open("x", newline="") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (output / "data").mkdir()
    for name, rows in datasets.items():
        path = output / "data" / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        require(pq.ParquetFile(path).metadata.num_rows == len(rows), f"Parquet population mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--interface-receipt", type=Path)
    parser.add_argument("--config", type=Path, default=REPO / "configs/analysis/fcc_performance_catalogue_v3.yaml")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    receipt_path = (args.interface_receipt or manifest_path.with_name("interface_validation.json")).resolve()
    manifest = load_product_manifest(manifest_path)
    require(manifest["manifest_status"] == "final_validated", "A final validated V2 manifest is required")
    receipt = load_interface_receipt(receipt_path, manifest_path, manifest)
    manifest_hash = receipt["manifest_sha256_by_relative_path"]["products.yaml"]
    config = load_config(args.config)
    out = args.output_dir.resolve()
    if config["schema_version"] in ("fcc_performance_catalogue_v2", "fcc_performance_catalogue_v3",
                                    "fcc_performance_catalogue_v4"):
        from scripts.analysis.run_phase2b_refinement import run_refinement
        run_refinement(config, manifest, receipt, manifest_path, receipt_path, args.config.resolve(), out)
        return
    out.mkdir(parents=True)

    inventory = CatalogueInventory()
    events, matches, taus, all_responses, _, _, _ = collect(manifest, receipt, manifest_path.parent, observer=inventory)
    responses = [row for row in all_responses
                 if all(row[field] is not None and math.isfinite(row[field])
                        for field in ("p_ratio", "energy_ratio", "truth_p", "truth_energy", "truth_costheta"))]
    tables, type_pairs = prepare_tables(config, events, matches, taus, responses, inventory)
    check = validate_scope(manifest, receipt, events, matches, taus, responses, inventory, tables, type_pairs)
    check["nonfinite_response_pairs_excluded"] = len(all_responses) - len(responses)
    write_outputs(out, tables, {
        "events": events, "selected_mc": list(inventory.truth.values()), "pandora_pfos": list(inventory.pfos.values()),
        "truth_matching": matches, "terminal_taus": taus, "tau_visible_products": inventory.tau_products,
        "exclusive_response": responses, "exclusive_type_pairs": type_pairs,
    })
    check["plots"] = write_plots_and_docs(out, manifest["sample"], tables, check)
    (out / "CONFIG.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    metadata = {"sample": manifest["sample"], "campaign_id": manifest["campaign_id"],
                "manifest": str(manifest_path), "manifest_sha256": manifest_hash,
                "interface_receipt": str(receipt_path), "interface_receipt_sha256": digest(receipt_path),
                "config_sha256": digest(args.config), "effective_config_sha256": digest(out / "CONFIG.yaml"),
                "script_sha256": digest(__file__),
                "shared_phase2a_sha256": digest(Path(__file__).with_name("run_phase2a_performance.py")),
                "plot_module_sha256": digest(REPO / "modules/fcc_performance_catalogue_plots.py"),
                "tausfccee_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                "software": manifest["software"], "detector": manifest["detector"],
                "reconstruction": manifest["reconstruction"], "runtime": {
                    "python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa.__version__,
                }}
    (out / "PROVENANCE.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "OUTPUT_VALIDATION.json").write_text(json.dumps(check, indent=2) + "\n")
    print(f"PASS: {check['events']:,} events, {check['pfos']:,} PFOs, {len(check['plots'])} figures in {out}", flush=True)


if __name__ == "__main__":
    main()
