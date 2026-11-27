from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from modules.fcc_mc_comparison import load_sample
from modules.fcc_workflow_interface import load_product_manifest


EXAMPLE = (Path(__file__).resolve().parents[1]
           / "configs/interfaces/example_workflow_product_manifest.yaml")


class ComparisonManifestTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "manifest.json"
        self.manifest = load_product_manifest(EXAMPLE)
        template = self.manifest["products"][0]
        self.manifest["products"] = []
        self.spec = {
            "adapter": "workflow_manifest", "manifest": str(self.path),
            "internal_name": "P8H", "presentation_label": "Pythia",
            "association_methods": ["Lancestor"], "collect_tau_topology": False,
            "expected_events": 3,
        }
        for index, (source_id, count) in enumerate((("910000000", 1), ("910000001", 2))):
            entry = deepcopy(template)
            entry.update(source_file_id=source_id, event_count=count)
            entry["input_artifact"]["uri"] = f"{source_id}.hepmc"
            for field, extension in (("rec", "root"), ("direct_assignment", "parquet"),
                                     ("ancestor_assignment", "parquet")):
                entry[field].update(uri=f"{source_id}_{field}.{extension}", event_count=count)
            (self.directory / entry["rec"]["uri"]).write_text("synthetic REC")
            direct = [dict(source_file_id=source_id, source_file=entry["rec"]["uri"],
                           event_in_file=0, pfo_index=0, pfo_type=22, pfo_energy=float(count),
                           pfo_px=1., pfo_py=0., pfo_pz=0., truthlink_status="assigned",
                           assigned_mc_index=0)]
            ancestor = [dict(sample="P8H", source_file_id=source_id, event_in_file=0,
                             pfo_index=0, ancestor_status="assigned", ancestor_mc_index=0)]
            self.manifest["products"].append(entry)
            self.write_rows(index, "direct", direct)
            self.write_rows(index, "ancestor", ancestor)
        self.write_manifest()

    def write_manifest(self):
        self.path.write_text(json.dumps(self.manifest))

    def product_path(self, index, level):
        return self.directory / self.manifest["products"][index][f"{level}_assignment"]["uri"]

    def write_rows(self, index, level, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.product_path(index, level))

    def load(self, pfo_index=0):
        pfo = SimpleNamespace(getObjectID=lambda: SimpleNamespace(index=pfo_index))

        photon = SimpleNamespace(
            getPDG=lambda: 22, getGeneratorStatus=lambda: 1,
            getCharge=lambda: 0., getEnergy=lambda: 1.,
            getMomentum=lambda: SimpleNamespace(x=1., y=0., z=0.),
            getParents=list, getDaughters=list,
        )

        def events(rec):
            count = 1 if Path(rec).name.startswith("910000000") else 2
            frames = [{"MCParticles": [photon], "PandoraPFOs": [pfo]}]
            return frames + [{"MCParticles": [], "PandoraPFOs": []}] * (count - 1)

        with patch("podio.root_io.Reader", side_effect=lambda rec:
                   SimpleNamespace(get=lambda _: events(rec))):
            return load_sample(self.spec)

    def test_canonical_two_files_with_colliding_local_event_and_pfo_indices(self):
        result = self.load()
        self.assertEqual(result.expected_events, 3)
        self.assertEqual(result.pfo_coverage[0]["N_all_PFO"], 2)
        self.assertEqual(result.provenance["source_file_ids"], ["910000000", "910000001"])
        self.assertEqual(result.provenance["campaign_id"], self.manifest["campaign_id"])
        self.assertEqual(
            [(row["sample"], row["source_file_id"], row["event_in_file"],
              row["representative_pfo_index"], row["reco_energy"]) for row in result.pairs],
            [("P8H", "910000000", 0, 0, 1.), ("P8H", "910000001", 0, 0, 2.)],
        )
        self.spec.update(expected_events=2, include_source_ids=["910000001"])
        self.assertEqual(self.load().pfo_coverage[0]["N_all_PFO"], 1)

    def test_invalid_v2_does_not_fall_back_to_csv(self):
        self.manifest["association_contract"] = "invalid"
        self.write_manifest()
        self.spec["columns"] = {"source_id": "unused"}
        with patch("modules.fcc_mc_comparison.read_csv") as csv_reader:
            with self.assertRaisesRegex(ValueError, "association contract"):
                self.load()
            csv_reader.assert_not_called()

    def test_rejects_manifest_from_another_sample(self):
        self.spec["internal_name"] = "W"
        with self.assertRaisesRegex(ValueError, "manifest sample"):
            self.load()

    def test_rejects_intermediate_manifest(self):
        self.manifest["manifest_status"] = "intermediate"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "final_validated"):
            self.load()

    def test_rejects_invalid_assignment_keys(self):
        for level, changes, pattern in (
            ("ancestor", {"sample": "W"}, "assignment sample"),
            ("ancestor", {"source_file_id": "910000001"}, "source_file_id"),
            ("direct", {"source_file_id": "910000001"}, "source_file_id"),
            ("direct", {"source_file": "another_REC.root"}, "source REC"),
            ("direct", {"event_in_file": 1}, "event/PFO indices"),
            ("ancestor", {"pfo_index": -1}, "event/PFO indices"),
            ("ancestor", {"pfo_index": 1}, "PFO keys differ"),
        ):
            with self.subTest(level=level, changes=changes):
                original = pq.read_table(self.product_path(0, level)).to_pylist()
                self.write_rows(0, level, [{**original[0], **changes}])
                try:
                    with self.assertRaisesRegex(ValueError, pattern):
                        self.load()
                finally:
                    self.write_rows(0, level, original)

    def test_rejects_duplicate_direct_or_ancestor_keys(self):
        for level in ("direct", "ancestor"):
            with self.subTest(level=level):
                original = pq.read_table(self.product_path(0, level)).to_pylist()
                self.write_rows(0, level, original * 2)
                try:
                    with self.assertRaisesRegex(ValueError, "duplicate assignment key"):
                        self.load()
                finally:
                    self.write_rows(0, level, original)

    def test_rejects_matching_assignment_keys_absent_from_rec(self):
        with self.assertRaisesRegex(ValueError, "PFO inventory differs from REC"):
            self.load(pfo_index=1)

    def test_explicit_legacy_csv_accepts_historical_assignment_columns(self):
        entry = self.manifest["products"][0]
        for level in ("direct", "ancestor"):
            table = pq.read_table(self.product_path(0, level))
            pq.write_table(table.select([name for name in table.column_names
                                         if name not in {"sample", "source_file_id", "source_file"}]),
                           self.product_path(0, level))
        csv = self.directory / "products.csv"
        rec, direct, ancestor = (self.directory / entry[field]["uri"]
                                 for field in ("rec", "direct_assignment", "ancestor_assignment"))
        csv.write_text(f"id,rec,direct,ancestor\n910000000,{rec},{direct},{ancestor}\n")
        self.spec.update(manifest=str(csv), expected_events=1, events_per_file=1,
                         columns={"source_id": "id", "rec": "rec",
                                  "direct": "direct", "ancestor": "ancestor"})
        self.assertEqual(self.load().pfo_coverage[0]["N_all_PFO"], 1)
