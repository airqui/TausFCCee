"""Focused regression tests for catalogue binning and selection bookkeeping."""

from pathlib import Path
import math

import pytest

from scripts.analysis.run_phase2a_performance import matching_tables
from scripts.analysis.run_phase2b_catalogue import binned_rows, load_config, response_trends, split_tau_category


def test_spectral_bin_edges_and_undefined_angle():
    rows = binned_rows([0, .5, 2, 3, None], [0, 1, 2])
    assert [row["count"] for row in rows] == [2, 0, 2, 1]
    angular = binned_rows([-1, 0, 1, None], [-1, 0, 1], overflow=False)
    assert [row["count"] for row in angular] == [1, 2, 1]
    with pytest.raises(ValueError, match="Histogram flow"):
        binned_rows([1.1], [-1, 0, 1], overflow=False)


def test_zero_species_and_empty_bins_remain_explicit():
    selected = {"method": "L_ancestor", "species": "photon", "energy_gev": 1.0,
                "outcome": "associated_unique", "pfo_multiplicity": 1}
    totals, bins = matching_tables([selected], species_names=["photon", "proton"],
                                  bins_by_variable={"energy_gev": [0, 1, math.inf]})
    assert len(totals) == 4 and len(bins) == 8
    assert all(row["denominator"] == row["numerator"] == 0 and
               row["fraction"] is row["low68"] is row["high68"] is None
               for row in [*totals, *bins] if row["species"] == "proton")
    photon = [row for row in bins if (row["method"], row["species"]) == ("L_ancestor", "photon")]
    assert [row["denominator"] for row in photon] == [0, 1]
    assert [row["fraction"] for row in photon] == [None, 1.0]


def test_response_trends_retains_populations_below_threshold():
    config = load_config(Path("configs/analysis/fcc_performance_catalogue_v1.yaml"))
    rows = [{"charge_class": "charged", "truth_p": 100., "truth_costheta": 1., "p_ratio": 1.02}]
    trends = list(response_trends(rows, config["bins"], 2))
    assert sum(row["N"] for row in trends) == 2
    assert all(row["median"] is None and row["central68_halfwidth"] is None for row in trends)
    assert next(row for row in trends if row["axis"] == "p_gev" and row["N"])["high"] == math.inf
    assert next(row for row in trends if row["axis"] == "costheta" and row["N"])["high"] == 1


def test_tau_categories_keep_one_and_multiple_pi0_disjoint():
    assert split_tau_category("hadronic_1prong_with_pi0", 1) == "hadronic_1prong_one_pi0"
    assert split_tau_category("hadronic_1prong_with_pi0", 2) == "hadronic_1prong_multiple_pi0"
    assert split_tau_category("electron_leptonic", 0) == "electron_leptonic"
    with pytest.raises(ValueError, match="explicit pi0"):
        split_tau_category("hadronic_1prong_with_pi0", 0)


def test_fiducial_thresholds_are_strict_and_labels_follow_config():
    from scripts.analysis.run_phase2b_refinement import accepted, selection_specs

    config = {"selections": {"inclusive": {}, "fiducial": {"p_min_gev": 1.25, "abs_costheta_max": .9}}}
    (inclusive, _, _), (slug, cuts, caption) = selection_specs(config)
    assert inclusive == "inclusive" and slug == "fiducial_p1p25_costheta09"
    assert "1.25 GeV" in caption and "0.9" in caption
    assert accepted({"p_gev": 0, "costheta": None}, {})
    assert accepted({"p_gev": 1.26, "costheta": -.89}, cuts)
    assert not accepted({"p_gev": 1.25, "costheta": 0}, cuts)
    assert not accepted({"p_gev": 2, "costheta": -.9}, cuts)
    assert not accepted({"p_gev": 2, "costheta": None}, cuts)


def test_photon_origin_uses_frozen_beam_evidence_and_tau_precedence():
    from scripts.analysis.run_phase2b_refinement import classify_photon

    def classify(parents, pdgs, *, status=4, beam=45.6):
        ancestors = set(range(len(pdgs)-1))
        return classify_photon(parents, pdgs, len(pdgs)-1, ancestors, beam,
                               lambda _: (status, 45.6, .9999))

    positive = classify([[], [0], [1]], [11, 11, 22])
    assert positive["photon_origin"] == "explicit_ISR" and positive["beam_root_index"] == 0
    assert classify([[], [0], [1]], [11, 11, 22], status=2)["photon_origin"] == "electron_parent_non_tau_unresolved"
    assert classify([[], [0]], [-11, 22], beam=None)["photon_origin"] == "positron_parent_non_tau_unresolved"
    assert classify([[]], [22])["photon_origin"] == "parentless_unresolved"
    assert classify([[], [0], [1]], [11, 15, 22])["photon_origin"] == "tau_direct_daughter_unresolved"
    assert classify([[], [0], [1], [2]], [11, -15, 111, 22])["photon_origin"] == "tau_decay_pi0"
    tied = classify([[], [], [0, 1]], [11, -11, 22])
    assert tied["photon_origin_group"] == "Unresolved non-tau" and not tied["beam_chain_positive"]
    assert classify([[], [0]], [211, 22])["photon_origin_group"] == "Other non-tau"


def test_daughter_denominators_include_empty_and_retain_original_category():
    from scripts.analysis.run_phase2b_refinement import daughter_tables, type_label

    event = {"sample": "sample", "source_file_id": "0007", "event_in_file": 0}
    category = "hadronic_3prong_with_pi0"
    tau = {**event, "tau_index": 0, "category": category, "tau_charge_e": -1}
    daughter = {**tau, "pdg": -211, "charge_e": -1}
    daughter_two = {**tau, "pdg": 211, "charge_e": 1}
    two_parents = [tau, {**tau, "tau_index": 1}]
    signed, means, multiplicities = daughter_tables(two_parents, [daughter, daughter_two])
    prongs = next(row for row in means if row["category"] == category and row["species"] == "Charged pion")
    assert prongs["taus"] == 2 and prongs["particles"] == 2 and prongs["mean_per_tau"] == 1
    assert {row["pdg"] for row in signed} == {-211, 211}
    assert any(row["tau_charge_e"] == -1 and row["group"] == "visible_charged"
               and row["value"] == 0 and row["count"] == 1 for row in multiplicities)
    assert type_label(-211) == type_label(211) and type_label(211) != type_label(321)


def test_azimuth_antipodal_boundary_residual_and_undefined_bin():
    from modules.fcc_catalogue_v3 import azimuth, canonical_phi, signed_delta_phi_mrad

    assert canonical_phi(math.pi) == canonical_phi(-math.pi) == -math.pi
    assert canonical_phi(3 * math.pi) == -math.pi
    assert azimuth({"phi": 0.0, "pt": 0.0}) is None
    assert signed_delta_phi_mrad(None, 0.0) is None
    assert signed_delta_phi_mrad(-math.pi + .001, math.pi - .001) == pytest.approx(2.0)
    assert signed_delta_phi_mrad(math.pi - .001, -math.pi + .001) == pytest.approx(-2.0)
    match = {"method": "L_ancestor", "species": "Photon", "outcome": "associated_unique", "pfo_multiplicity": 1}
    _, rows = matching_tables(
        [{**match, "phi_rad": canonical_phi(math.pi)}, {**match, "phi_rad": None}],
        bins_by_variable={"phi_rad": [-math.pi, 0, math.pi]}, methods=("L_ancestor",),
    )
    assert [r["denominator"] for r in rows] == [1, 0, 1]
    assert rows[-1]["low"] is rows[-1]["high"] is None


def test_nonaccepted_fraction_reflects_wilson_bounds_and_empty_rows():
    from modules.fcc_catalogue_v3 import complement
    from scripts.analysis.run_phase2a_performance import fraction

    original = fraction(998, 1000)
    inverted = complement(original)
    assert inverted["fraction"] == .002
    assert inverted["low68"] == 1 - original["high68"]
    assert inverted["high68"] == 1 - original["low68"]
    assert complement(fraction(0, 0)) == {"fraction": None, "low68": None, "high68": None}


def test_pandora_matrices_count_all_truth_all_pfos_and_empty_kaon_axis():
    from types import SimpleNamespace
    from modules.fcc_catalogue_v3 import pandora_matrices
    from scripts.analysis.run_phase2b_refinement import type_label

    event = {"sample": "sample", "source_file_id": "0001", "event_in_file": 0}

    def truth(idx, pdg, multiplicity, outcome, representative):
        return {**event, "truth_index": idx, "pdg": pdg, "pfo_multiplicity": multiplicity,
                "outcome": outcome, "representative_pfo_index": representative, "method": "L_ancestor"}

    rows = [truth(0, -321, 1, "associated_unique", 0),
            truth(1, 321, 2, "associated_unique", 1),
            truth(2, 211, 2, "ambiguous_multiple_pfo", None),
            truth(3, 321, 0, "association_unmatched", None),
            truth(4, 2112, 1, "associated_unique", 5)]

    def pfo(idx, pdg, target, status):
        return {**event, "pfo_index": idx, "pdg": pdg, "ancestor_truth_index": target,
                "ancestor_truth_pdg": rows[target]["pdg"] if target is not None else None, "ancestor_status": status}

    pfos = [pfo(0, -211, 0, "same_direct_selected"),
            pfo(1, 211, 1, "same_direct_selected"), pfo(2, -211, 1, "same_direct_selected"),
            pfo(3, 211, 2, "same_direct_selected"), pfo(4, 211, 2, "same_direct_selected"),
            pfo(5, 2112, 4, "promoted_unique_ancestor"), pfo(6, 2112, None, "nearby_ambiguous"),
            pfo(7, 2112, None, "direct_unassigned")]
    scope = ("sample", "0001", 0)
    inventory = SimpleNamespace(pfos={(*scope, r["pfo_index"]): r for r in pfos},
                                truth={(*scope, r["truth_index"]): r for r in rows})
    tables, checks = pandora_matrices(rows[:4], pfos, inventory, {"Charged kaon": [-321, 321]}, type_label)
    assert checks["all_selected_truth"] == 4 and checks["all_selected_pfos"] == 8
    assert {name: n for name, n in checks["truth_charged_kaon_outcomes"].items() if n} == {
        "Charged pion": 1, "Multiple PFOs (ranked)": 1, "No accepted association": 1}
    purity = tables["pandora_type_purity"]
    assert all(r["denominator"] == r["numerator"] == 0 and r["percent"] is None
               for r in purity if r["pandora_type"] == "Charged kaon")
    assert {r["associated_truth"]: r["numerator"] for r in purity if r["pandora_type"] == "Neutron" and r["numerator"]} == {
        "Neutron": 1, "Ambiguous ancestry": 1, "Unresolved ancestry": 1}
    assert next(r for r in purity if r["associated_truth"] == "Charged kaon"
                and r["pandora_type"] == "Charged pion")["numerator"] == 3


def test_daughter_empirical_variance_keeps_zero_count_parent():
    from scripts.analysis.run_phase2b_refinement import daughter_tables

    def tau(n):
        return {"sample": "s", "source_file_id": "0001", "event_in_file": 0, "tau_index": n,
                "category": "hadronic_3prong_no_pi0", "tau_charge_e": 1}

    daughters = [{**tau(0), "pdg": code, "charge_e": charge} for code, charge in ((211, 1), (-211, -1))]
    _, rows, _ = daughter_tables([tau(0), tau(1)], daughters, moments=True)
    row = next(r for r in rows if r["category"] == tau(0)["category"] and r["species"] == "Charged pion")
    assert row["particles"] == 2 and row["sum_squared_multiplicity"] == 4
    assert row["mean_per_tau"] == row["variance_per_tau"] == row["std_per_tau"] == 1
    assert row["annotate"]
