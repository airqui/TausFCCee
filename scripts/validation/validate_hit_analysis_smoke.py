#!/usr/bin/env python3
"""Validate a tiny G run and its data-only interoperability with L products."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from modules.fcc_hit_analysis_identity import load_hit_workflow_manifest, manifest_local_path
from modules.fcc_workflow_interface import (
    PRODUCT_MANIFEST_SCHEMA,
    load_product_manifest,
    read_association_table,
)


def stable_source_id(raw_file_ordinal: int, inputs: list[dict]) -> str:
    if not 0 <= int(raw_file_ordinal) < len(inputs):
        raise ValueError(f"G source-file ordinal outside manifest: {raw_file_ordinal}")
    return str(inputs[int(raw_file_ordinal)]["source_file_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hit-manifest", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--workflow-manifest", type=Path, required=True)
    parser.add_argument("--golden-g-pfo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        raise FileExistsError(args.output)

    workflow = load_product_manifest(args.workflow_manifest)
    sample = workflow["sample"]
    g_table = pq.read_table(args.result_dir / "association_results_full_dR.parquet")
    canonical_g = "sample" in g_table.column_names
    canonical_workflow = workflow["schema_version"] == PRODUCT_MANIFEST_SCHEMA
    if canonical_workflow:
        _, products = load_hit_workflow_manifest(args.workflow_manifest)
        if len(products) != 1:
            raise ValueError("the event-0 smoke fixture requires a single workflow REC")
        rec, product = next(iter(products.items()))
        assignment_paths = {
            level: manifest_local_path(args.workflow_manifest, product[f"{level}_assignment"]["uri"])
            for level in ("direct", "ancestor")
        }
    else:
        product = workflow["products"][0]
        assignment_paths = {level: product[f"{level}_assignment"] for level in ("direct", "ancestor")}

    if canonical_g:
        if not canonical_workflow:
            raise ValueError("V2 HitAnalysis output requires a V2 workflow manifest")
        _, hit_products = load_hit_workflow_manifest(args.hit_manifest, sample)
        if rec not in hit_products or hit_products[rec]["source_file_id"] != product["source_file_id"]:
            raise ValueError("HitAnalysis and workflow manifests disagree on REC identity")
    else:
        hit_manifest = yaml.safe_load(args.hit_manifest.read_text())
        if hit_manifest["sample"] != sample:
            raise ValueError("HitAnalysis input manifest sample does not match workflow sample")
        inputs = hit_manifest.get("inputs")
        if inputs is None:
            raise ValueError("legacy G output requires a legacy HitAnalysis input manifest")

    mapped = []
    for row in g_table.to_pylist():
        if canonical_g:
            if row["sample"] != sample or row["source_file_id"] != product["source_file_id"]:
                raise ValueError("G sample/source identity does not match workflow manifest")
            source_id = row["source_file_id"]
            expected_name = Path(rec).name
        else:
            ordinal = int(row["source_file_id"])
            source_id = stable_source_id(ordinal, inputs)
            expected_name = Path(inputs[ordinal]["path"]).name
        if row["source_file"] != expected_name:
            raise ValueError("G source filename does not match input manifest")
        mapped.append({**row, "stable_source_file_id": source_id})

    direct = read_association_table(assignment_paths["direct"], "direct").to_pylist()
    ancestor = read_association_table(assignment_paths["ancestor"], "ancestor").to_pylist()

    def assignment_keys(rows, level):
        keys = []
        for row in rows:
            row_sample = row.get("sample", sample)
            if row_sample != sample or str(row["source_file_id"]) != str(product["source_file_id"]):
                raise ValueError("workflow assignment sample/source does not match manifest")
            if canonical_workflow and level == "direct":
                source = row.get("source_file")
                if source is None and "sample" not in row:
                    raise ValueError("V2 direct assignment requires sample or source_file")
                if source is not None and str(manifest_local_path(args.workflow_manifest, source)) != rec:
                    raise ValueError("direct assignment source REC does not match workflow manifest")
            keys.append((row_sample, str(row["source_file_id"]), int(row["event_in_file"]), int(row["pfo_index"])))
        return keys

    direct_keys = assignment_keys(direct, "direct")
    ancestor_keys = assignment_keys(ancestor, "ancestor")
    matched = sorted(
        (int(row["reco"]), int(row["gen"]), int(row["Gen_pid"]))
        for row in mapped if int(row["reco"]) >= 0 and int(row["gen"]) >= 0
    )
    golden = pq.read_table(args.golden_g_pfo, filters=[("event_in_file", "=", 0)]).to_pylist()
    golden_matched = sorted(
        (int(row["pfo_index"]), int(row["G_mc_index"]), int(row["G_mc_pdg"]))
        for row in golden if row["G_status"] == "assigned"
    )
    stable_ids = {row["stable_source_file_id"] for row in mapped}
    event_keys = {(sample, row["stable_source_file_id"], int(row["event_in_file"])) for row in mapped}
    reco_indices = [int(row["reco"]) for row in mapped if int(row["reco"]) >= 0]
    pfo_keys_compatible = set(direct_keys) == {
        (sample, row["stable_source_file_id"], int(row["event_in_file"]), int(row["reco"]))
        for row in mapped if int(row["reco"]) >= 0
    }
    result = {
        "schema_version": "fcc_tau_g_hit_analysis_smoke_v1",
        "status": "PASS",
        "events": len(event_keys),
        "g_rows": len(mapped),
        "selected_truth_rows": sum(int(row["gen"]) >= 0 for row in mapped),
        "matched_rows": len(matched),
        "unmatched_truth_rows": sum(int(row["gen"]) >= 0 and int(row["reco"]) < 0 for row in mapped),
        "fake_pfo_rows": sum(int(row["gen"]) < 0 and int(row["reco"]) >= 0 for row in mapped),
        "pfo_count": len(reco_indices),
        "source_identity_mode": "workflow_manifest_v2" if canonical_g else "legacy_input_ordinal",
        "raw_source_file_ordinals": [] if canonical_g else sorted({int(row["source_file_id"]) for row in mapped}),
        "stable_source_file_ids": sorted(stable_ids),
        "dedup_mode": "reco",
        "duplicate_reco_indices": len(reco_indices) - len(set(reco_indices)),
        "direct_rows": len(direct),
        "ancestor_rows": len(ancestor),
        "duplicate_direct_keys": len(direct_keys) - len(set(direct_keys)),
        "duplicate_ancestor_keys": len(ancestor_keys) - len(set(ancestor_keys)),
        "direct_ancestor_keys_equal": set(direct_keys) == set(ancestor_keys),
        "g_l_pfo_keys_compatible_after_manifest_mapping": pfo_keys_compatible,
        "historical_g_pfo_mapping_equal": matched == golden_matched,
        "historical_g_pfo_mapping_rows": len(golden_matched),
        "g_full_regression_fixture_status": "G_GOLDEN_FULL_COUNT_FIXTURE_STILL_MISSING",
        "note": "The independent historical product validates event-0 PFO-to-MC mapping, not the complete raw G row set.",
    }
    passed = (
        event_keys == {(sample, str(product["source_file_id"]), 0)} and result["g_rows"] > 0 and result["pfo_count"] == len(direct)
        and stable_ids == {str(product["source_file_id"])}
        and result["duplicate_reco_indices"] == 0
        and result["duplicate_direct_keys"] == 0 and result["duplicate_ancestor_keys"] == 0
        and result["direct_ancestor_keys_equal"] and pfo_keys_compatible
        and result["historical_g_pfo_mapping_equal"]
    )
    result["status"] = "PASS" if passed else "FAIL"
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
