import hashlib
import json

import pytest

from modules.fcc_workflow_interface import load_interface_receipt


@pytest.fixture
def scope(tmp_path):
    manifest_path = tmp_path / "products.yaml"
    manifest_path.write_text("campaign manifest\n")
    manifest = {"campaign_id": "example", "sample": "P8",
                "products": [{"source_file_id": "1", "event_count": 2}]}
    receipt = {"status": "PASS", "sample": "P8", "campaign_id": "example",
               "event_keys": 2, "pfo_keys": 3}
    return manifest_path, manifest, receipt, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


@pytest.mark.parametrize("lustre_style", [False, True])
def test_receipt_loads_both_supported_formats(scope, tmp_path, lustre_style):
    manifest_path, manifest, receipt, checksum = scope
    if lustre_style:
        receipt.update(manifests={str(manifest_path): checksum}, empty_events=[["P8", "1", 1]],
                       sources=[{"source_file_id": "1", "events": 2, "pfos": 3}])
        alias = tmp_path / "manifest-alias.yaml"
        alias.symlink_to(manifest_path)
        manifest_path = alias
    else:
        receipt.update(manifest_sha256_by_relative_path={"products.yaml": checksum},
                       zero_pfo_event_keys=[["P8", "1", 1]], sources={"1": {"events": 2, "pfos": 3}})
    path = tmp_path / "interface_validation.json"
    path.write_text(json.dumps(receipt))
    normalized = load_interface_receipt(path, manifest_path, manifest)
    assert normalized["zero_pfo_event_keys"] == [["P8", "1", 1]]
    assert normalized["sources"]["1"]["pfos"] == 3
    assert normalized["manifest_sha256_by_relative_path"]["products.yaml"] == checksum


@pytest.mark.parametrize("failure, message", [
    ("checksum", "checksum"),
    ("foreign_manifest_path", "checksum"),
    ("duplicate_source", "Duplicate source"),
    ("source_counts", "counts"),
    ("total", "totals"),
    ("foreign_empty_event", "Invalid zero-PFO"),
    ("duplicate_empty_event", "Duplicate zero-PFO"),
])
def test_lustre_receipt_rejects_invalid_provenance(scope, tmp_path, failure, message):
    manifest_path, manifest, receipt, checksum = scope
    source = {"source_file_id": "1", "events": 2, "pfos": 3}
    receipt.update(manifests={str(manifest_path): checksum}, empty_events=[["P8", "1", 1]],
                   sources=[source])
    if failure == "checksum":
        manifest_path.write_text("changed manifest")
    elif failure == "foreign_manifest_path":
        receipt["manifests"] = {str(tmp_path / "other" / "products.yaml"): checksum}
    elif failure == "duplicate_source":
        receipt["sources"].append(source)
    elif failure == "source_counts":
        source["events"] += 1
    elif failure == "total":
        receipt["pfo_keys"] += 1
    elif failure == "foreign_empty_event":
        receipt["empty_events"][0][1] = "2"
    elif failure == "duplicate_empty_event":
        receipt["empty_events"] *= 2
    path = tmp_path / "interface_validation.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=message):
        load_interface_receipt(path, manifest_path, manifest)
