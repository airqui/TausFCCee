from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import yaml

from modules.fcc_workflow_interface import authoritative_event_key, load_product_manifest
from modules.fcc_workflow_manifest_v2 import LEGACY_RELATIONS


REPO = Path(__file__).resolve().parents[1]
CANONICAL = REPO / "configs/interfaces/example_workflow_product_manifest.yaml"
HISTORICAL = REPO / "configs/interfaces/example_workflow_product_manifest_v1.yaml"


class WorkflowContractV2Test(unittest.TestCase):
    def canonical(self):
        return yaml.safe_load(CANONICAL.read_text())

    def load(self, data):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "products.yaml"
            path.write_text(yaml.safe_dump(data, sort_keys=False))
            return load_product_manifest(path)

    def assert_rejected(self, data, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            self.load(data)

    def test_valid_canonical_reco_mc_truth_link_manifest(self):
        data = load_product_manifest(CANONICAL)
        self.assertEqual(data["truth_relations"]["primary_collection"], "RecoMCTruthLink")
        self.assertEqual(data["association_contract"], "fcc_tau_association_v2")

    def test_valid_multifile_and_colliding_event_numbers(self):
        data = self.canonical()
        second = deepcopy(data["products"][0])
        second["source_file_id"] = "910000001"
        second["input_artifact"]["uri"] = "/data/input/out_1.hepmc"
        data["products"].append(second)
        self.assertEqual(len(self.load(data)["products"]), 2)
        self.assertNotEqual(
            authoritative_event_key("P8H", "910000000", 0),
            authoritative_event_key("P8H", "910000001", 0),
        )

    def test_missing_required_scientific_metadata(self):
        data = self.canonical()
        del data["products"][0]["truth_definition_version"]
        self.assert_rejected(data, "truth_definition_version")

    def test_duplicate_source_identity(self):
        data = self.canonical()
        data["products"].append(deepcopy(data["products"][0]))
        self.assert_rejected(data, "duplicate source_file_id")

    def test_mismatched_sample_identity(self):
        data = self.canonical()
        data["products"][0]["sample"] = "W"
        self.assert_rejected(data, "sample")

    def test_incorrect_event_count_metadata(self):
        data = self.canonical()
        data["products"][0]["ancestor_assignment"]["event_count"] = 999
        self.assert_rejected(data, "event_count")

    def test_missing_and_incorrect_relation_declarations(self):
        data = self.canonical()
        data["truth_relations"]["collections"] = [
            item for item in data["truth_relations"]["collections"]
            if item["name"] != "RecoMCTruthLink"
        ]
        self.assert_rejected(data, "missing required truth relation")
        data = self.canonical()
        data["truth_relations"]["primary_collection"] = "RecoMCTruthLinkTruthlinkV1"
        self.assert_rejected(data, "requires RecoMCTruthLink")

    def test_invalid_assignment_version(self):
        data = self.canonical()
        data["products"][0]["direct_assignment"]["definition_version"] = "truthlink_assignment_v2"
        self.assert_rejected(data, "definition_version")

    def test_missing_checksum_or_receipt(self):
        data = self.canonical()
        del data["products"][0]["rec"]["checksum"]
        self.assert_rejected(data, "checksum or provenance_receipt")

    def test_explicit_historical_truthlink_v1_compatibility(self):
        self.assertTrue(load_product_manifest(HISTORICAL)["schema_version"].endswith("_v1"))
        data = self.canonical()
        data["manifest_purpose"] = "historical_compatibility"
        relations = data["truth_relations"]
        relations.update({
            "profile": "legacy_truthlink_v1",
            "primary_collection": "RecoMCTruthLinkTruthlinkV1",
            "generation_mode": "historical_unknown",
            "compatibility_mode": "historical_read_only",
            "collections": [dict(item) for item in LEGACY_RELATIONS],
        })
        inventory = data["products"][0]["rec"]["collection_inventory"]
        canonical_names = {
            "RecoMCTruthLink", "MCTruthRecoLink", "MarlinTrkTracksMCTruthLink",
            "MCTruthMarlinTrkTracksLink", "ClusterMCTruthLink",
            "MCTruthClusterLink", "CalohitMCTruthLink",
        }
        inventory[:] = [item for item in inventory if item["name"] not in canonical_names]
        inventory.extend(
            {"name": item["name"], "collection_type": "relation", "total_entries": 0}
            for item in LEGACY_RELATIONS if item["required"]
        )
        self.assertEqual(self.load(data)["truth_relations"]["profile"], "legacy_truthlink_v1")

    def test_implicit_v1_fallback_is_rejected(self):
        data = self.canonical()
        data["truth_relations"]["primary_collection"] = "RecoMCTruthLinkTruthlinkV1"
        self.assert_rejected(data, "requires RecoMCTruthLink")

    def test_intermediate_must_be_explicit_but_may_be_incomplete(self):
        data = self.canonical()
        data["manifest_status"] = "intermediate"
        data["products"][0] = {"source_file_id": "910000000", "sample": "P8H"}
        self.assertEqual(self.load(data)["manifest_status"], "intermediate")

    def test_final_requires_relation_collection_inventory(self):
        data = self.canonical()
        data["products"][0]["rec"]["collection_inventory"] = []
        self.assert_rejected(data, "endpoint collections")


if __name__ == "__main__":
    unittest.main()
