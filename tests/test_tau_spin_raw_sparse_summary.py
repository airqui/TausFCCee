import csv
import json
from types import SimpleNamespace

from scripts.analysis.benchmark_tau_spin_raw_three_mc import (
    BIN_EDGES,
    BIN_LABELS,
    FROZEN_HASHES,
    channel_payload,
    summarize,
    parser,
    summarize_one_sample,
)


def test_sparse_summary_keeps_missing_fits_unavailable(tmp_path):
    inputs = {}
    for sample in ("KKMC", "P8", "W"):
        pi = [[0.2], [], [], []] if sample != "W" else [[], [], [], []]
        rho = [[0.4, -0.3], [], [], []] if sample == "KKMC" else [[], [], [], []]
        combined = [p + r for p, r in zip(pi, rho, strict=True)]
        n_pi, n_rho = sum(map(len, pi)), sum(map(len, rho))
        payload = {
            "sample": sample,
            "sample_label": f"{sample} fixture",
            "physics_implementation_hashes": FROZEN_HASHES,
            "bin_edges": BIN_EDGES,
            "pi": channel_payload(pi, pi_diagnostic=True),
            "rho": channel_payload(rho),
            "combined": channel_payload(combined),
            "channel_counts": {
                "valid_tau_pairs": n_pi + n_rho,
                "pi_nu_clean": n_pi,
                "rho_nu_clean": n_rho,
                "pi_rho_usable_total": n_pi + n_rho,
            },
        }
        inputs[sample] = tmp_path / f"{sample}.json"
        if sample == "P8":
            payload["pi"][BIN_LABELS[0]]["stat_error_3mean"] = float("nan")
        inputs[sample].write_text(json.dumps(payload, allow_nan=sample == "P8"))

    output = tmp_path / "summary"
    assert summarize(SimpleNamespace(kkmc=inputs["KKMC"], pythia8=inputs["P8"],
                                     whizard=inputs["W"], output_dir=output)) == 0

    summary = json.loads((output / "tau_spin_raw_three_mc_summary.json").read_text())
    empty = summary["samples"]["P8"]["pi"][BIN_LABELS[1]]
    assert empty["n"] == 0
    assert empty["p_hat"] is None
    one_event = summary["samples"]["P8"]["pi"][BIN_LABELS[0]]
    assert one_event["p_hat"] is not None
    assert one_event["stat_error_3mean"] is None
    assert summary["pi_rho_internal_consistency"]["KKMC"][BIN_LABELS[0]]["delta"] is not None
    missing = {"delta": None, "approx_sigma": None, "approx_z": None}
    assert summary["pi_rho_internal_consistency"]["P8"]["inclusive"] == missing
    assert summary["mc_pairwise_differences"]["pi"][BIN_LABELS[0]]["KKMC-W"] == missing
    with (output / "pl_pi_three_mc.csv").open(newline="") as stream:
        rows = {(row["sample"], row["bin"]): row for row in csv.DictReader(stream)}
    assert rows["P8", BIN_LABELS[1]]["P_L"] == ""
    assert float(rows["P8", BIN_LABELS[0]]["P_L"]) == one_event["p_hat"]
    with (output / "channel_yields.csv").open(newline="") as stream:
        yields = {row["sample"]: row for row in csv.DictReader(stream)}
    assert yields["W"]["combined_fraction_valid"] == ""
    assert len(list(output.glob("*.csv"))) == 6
    assert len(list(output.glob("*.png"))) == 4


    one = tmp_path / "single"
    args = parser().parse_args(["summarize_one_sample", "--input", str(inputs["P8"]),
                               "--output-dir", str(one)])
    assert summarize_one_sample(args) == 0
    single = json.loads((one / "summary.json").read_text())
    assert single["presentation_label"] == "P8 fixture"
    assert single["sample"] == summary["samples"]["P8"]
    assert single["pi_rho_internal_consistency"] == summary["pi_rho_internal_consistency"]["P8"]
    with (one / "pl_pi.csv").open(newline="") as stream:
        fits = {row["bin"]: row for row in csv.DictReader(stream)}
    assert fits[BIN_LABELS[1]]["P_L"] == ""
    assert float(fits[BIN_LABELS[0]]["P_L"]) == one_event["p_hat"]
    assert len(list(one.glob("*.csv"))) == 6
    assert len(list(one.glob("*.png"))) == 4
