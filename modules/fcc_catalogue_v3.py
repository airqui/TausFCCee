"""Azimuthal and stored Pandora-type observables for the Phase 2B catalogue."""

from collections import Counter
import math

from scripts.analysis.run_phase2a_performance import KEY_FIELDS, fraction, require

PHOTON_COHORTS = ("All photons", "Tau-linked photons", "Non-tau-linked photons")
EFFICIENCY_OUTCOMES = ("Multiple PFOs (ranked)", "Ambiguous tie", "No accepted association")
PURITY_OUTCOMES = ("Ambiguous ancestry", "Unresolved ancestry")


def canonical_phi(angle):
    """Express a finite azimuth on [-pi, pi), including the negative axis."""
    if -math.pi <= angle < math.pi:
        return angle
    return (angle + math.pi) % (2 * math.pi) - math.pi


def azimuth(kine):
    return canonical_phi(kine["phi"]) if kine["pt"] > 0 else None


def signed_delta_phi_mrad(reco, truth):
    if reco is None or truth is None:
        return None
    delta = reco - truth
    return 1000 * math.atan2(math.sin(delta), math.cos(delta))


def complement(row):
    if row["fraction"] is None:
        return {"fraction": None, "low68": None, "high68": None}
    return {"fraction": (row["denominator"] - row["numerator"]) / row["denominator"],
            "low68": 1 - row["high68"], "high68": 1 - row["low68"]}


def object_key(row, field):
    return (*[row[key] for key in KEY_FIELDS], row[field])


def percent_cell(n, denominator):
    values = fraction(n, denominator)
    values["percent"] = None if not denominator else 100 * values["fraction"]
    return values


def pandora_matrices(matches, pfos, inventory, configured, type_label):
    """Partition all selected truth rows and, independently, all selected PFOs."""
    # Charged kaon is a required empty axis if Pandora never emitted that code.
    pfo_codes = sorted({abs(row["pdg"]) for row in inventory.pfos.values()} | {321})
    scoped_truth = {abs(row["pdg"]) for row in inventory.truth.values()} | {321}
    scoped_truth.update(abs(code) for codes in configured.values() for code in codes)
    truth_codes = sorted(scoped_truth)
    pfo_labels = {code: type_label(code) for code in pfo_codes}
    truth_labels = {code: type_label(code) for code in truth_codes}

    counts = Counter()
    truth_totals, accepted, singleton, same = Counter(), Counter(), Counter(), Counter()
    seen_truth, seen_pfos = set(), set()
    for match in matches:
        uid = object_key(match, "truth_index")
        require(match["method"] == "L_ancestor" and uid not in seen_truth, "Invalid truth row in Pandora efficiency")
        seen_truth.add(uid)
        true_code = abs(match["pdg"])
        truth_totals[true_code] += 1
        multiplicity = match["pfo_multiplicity"]
        outcome = match["outcome"]
        accepted[true_code] += outcome == "associated_unique"
        if outcome == "associated_unique" and multiplicity == 1:
            pid = object_key(match, "representative_pfo_index")
            require(pid not in seen_pfos, "Repeated singleton PFO in Pandora efficiency")
            seen_pfos.add(pid)
            pfo = inventory.pfos[pid]
            require(pfo["ancestor_truth_index"] == match["truth_index"], "Singleton pair violates L_ancestor")
            code = abs(pfo["pdg"])
            singleton[true_code] += 1
            same[true_code] += code == true_code
            category = pfo_labels[code]
        elif outcome == "associated_unique" and multiplicity > 1:
            category = EFFICIENCY_OUTCOMES[0]
        elif outcome == "ambiguous_multiple_pfo" and multiplicity > 1:
            category = EFFICIENCY_OUTCOMES[1]
        else:
            require(outcome == "association_unmatched" and multiplicity == 0, f"Unexpected truth outcome {outcome}")
            category = EFFICIENCY_OUTCOMES[2]
        counts[true_code, category] += 1

    efficiency_axes = [*pfo_labels.values(), *EFFICIENCY_OUTCOMES]
    efficiency = [{"truth_species": truth_labels[code], "truth_abs_pdg": code, "pandora_outcome": category,
                   **percent_cell(counts[code, category], truth_totals[code])}
                  for code in truth_codes for category in efficiency_axes]
    require(all(sum(counts[code, label] for label in efficiency_axes) == truth_totals[code] for code in truth_codes)
            and sum(truth_totals.values()) == len(matches), "Pandora efficiency rows do not close")

    composition, reco_totals = Counter(), Counter()
    selected_pfo_ids = set()
    for pfo in pfos:
        pfo_key = object_key(pfo, "pfo_index")
        require(pfo_key not in selected_pfo_ids, "Repeated PFO in Pandora purity")
        selected_pfo_ids.add(pfo_key)
        code = abs(pfo["pdg"])
        reco_totals[code] += 1
        target = pfo["ancestor_truth_index"]
        if target is None:
            status = pfo["ancestor_status"]
            truth_label = PURITY_OUTCOMES[0] if "ambig" in status or "multiple" in status else PURITY_OUTCOMES[1]
        else:
            target_key = (*pfo_key[:3], target)
            true_pdg = pfo["ancestor_truth_pdg"]
            require(inventory.truth[target_key]["pdg"] == true_pdg, "Purity target differs from the stored MC particle")
            truth_label = truth_labels[abs(true_pdg)]
        composition[truth_label, code] += 1

    purity_axes = [*truth_labels.values(), *PURITY_OUTCOMES]
    purity = [{"associated_truth": label, "pandora_type": pfo_labels[code], "pfo_abs_pdg": code,
               **percent_cell(composition[label, code], reco_totals[code])}
              for label in purity_axes for code in pfo_codes]
    require(all(sum(composition[label, code] for label in purity_axes) == reco_totals[code] for code in pfo_codes)
            and sum(reco_totals.values()) == len(pfos), "Pandora purity columns do not close")

    summaries = []
    for code in sorted(set(truth_codes) | set(pfo_codes)):
        label = type_label(code)
        for estimator, n, denominator in (
            ("accepted L_ancestor association", accepted[code], truth_totals[code]),
            ("singleton L_ancestor coverage", singleton[code], truth_totals[code]),
            ("Pandora-type efficiency", same[code], truth_totals[code]),
            ("conditional same-type fraction", same[code], singleton[code]),
            ("Pandora-type purity", composition[label, code], reco_totals[code]),
        ):
            summaries.append({"species": label, "abs_pdg": code, "estimator": estimator,
                              **percent_cell(n, denominator)})

    checks = {"efficiency_rows_closed": len(truth_codes), "purity_columns_closed": len(pfo_codes),
              "all_selected_truth": len(matches), "all_selected_pfos": len(pfos),
              "pandora_assigned_charged_kaons": reco_totals[321],
              "truth_charged_kaons": truth_totals[321],
              "truth_charged_kaon_outcomes": {label: counts[321, label] for label in efficiency_axes}}
    return {"pandora_type_efficiency": efficiency, "pandora_type_purity": purity,
            "pandora_type_metrics": summaries}, checks
