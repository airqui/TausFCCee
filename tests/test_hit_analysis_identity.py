from copy import deepcopy
import json
import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq
import yaml

from HitAnalysis import particle_level_analisis_parallel as hit
from modules.fcc_hit_analysis_identity import (
    load_hit_workflow_manifest,
    match_hit_rec_inputs,
    worker_source_identities,
)
from scripts.validation import validate_hit_analysis_smoke


REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "configs/interfaces/example_workflow_product_manifest.yaml"


class HitAnalysisIdentityTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "products.yaml"
        self.data = yaml.safe_load(EXAMPLE.read_text())
        template = self.data["products"][0]
        self.data["products"] = []
        self.paths = []
        for source_id, directory in (("000123", "a"), ("stable-b", "b")):
            path = self.root / directory / "same.root"
            path.parent.mkdir()
            path.write_text("synthetic REC")
            self.paths.append(str(path))
            entry = deepcopy(template)
            entry.update(source_file_id=source_id, event_count=1)
            entry["input_artifact"]["uri"] = f"{directory}/input.hepmc"
            for field in ("rec", "direct_assignment", "ancestor_assignment"):
                entry[field]["event_count"] = 1
            entry["rec"]["uri"] = f"{directory}/same.root"
            self.data["products"].append(entry)
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(yaml.safe_dump(self.data))

    def worker(self, paths, canonical=True, offset=0):
        sources = sample = None
        if canonical:
            sample, products = load_hit_workflow_manifest(self.manifest)
            paths = match_hit_rec_inputs(products, paths)
            sources = worker_source_identities(products)

        def particle(energy):
            return SimpleNamespace(
                getObjectID=lambda: SimpleNamespace(index=0), getPDG=lambda: 22,
                getGeneratorStatus=lambda: 1, getEnergy=lambda: energy,
                getMomentum=lambda: SimpleNamespace(x=energy, y=0., z=0.),
            )

        def reader(filenames):
            energy = self.paths.index(filenames[0]) + 1.
            sim, reco = particle(energy), particle(energy + 0.5)
            link = SimpleNamespace(getTo=lambda: sim, getFrom=lambda: reco, getWeight=lambda: .9)
            event = {"MCParticles": [sim], "PandoraPFOs": [reco], "RecoMCTruthLink": [link]}
            return SimpleNamespace(get=lambda _: [event])

        def geometric(event, *args, **kwargs):
            return pd.DataFrame([dict(gen=0, reco=0, Gen_pid=22, Reco_pid=22,
                                      Gen_energy=event["MCParticles"][0].getEnergy())])

        config = dict(neutral_recover_cfg={}, cuts={}, photon_config={}, test_extremes=False,
                      test_pfo=False, gatr_results_path=None, pfobjects="PandoraPFOs",
                      outputpath=str(self.root), dedup_mode="reco", weight_mode="raw",
                      workflow_sources=sources, workflow_sample=sample)
        with (patch.object(hit.root_io, "Reader", side_effect=reader),
              patch.object(hit, "get_reco_mc_links_by_dR", side_effect=geometric),
              patch.object(logging, "getLogger", return_value=SimpleNamespace(
                  handlers=[], info=lambda *args: None, warning=lambda *args: None)),
              patch.object(logging, "basicConfig")):
            return hit.process_chunk(paths, {}, offset, config, 0)

    def test_reordering_preserves_both_association_tables_and_parquet_identity(self):
        forward = self.worker(self.paths)
        reverse = self.worker(self.paths[::-1])
        key = ["sample", "source_file_id", "event_in_file", "reco"]
        for index, (left, right) in enumerate(zip(forward, reverse)):
            with self.subTest(table=index):
                pd.testing.assert_frame_equal(
                    left.sort_values(key).reset_index(drop=True),
                    right.sort_values(key).reset_index(drop=True),
                )
                self.assertEqual(left[key].values.tolist(),
                                 [["P8H", "000123", 0, 0], ["P8H", "stable-b", 0, 0]])
                self.assertEqual(left["event_id"].nunique(), 2)
                path = hit.save_dataframe(left, self.root, f"association_{index}")
                self.assertEqual(pq.read_table(path)["source_file_id"].to_pylist(), ["000123", "stable-b"])

    def test_legacy_worker_keeps_ordinals_and_original_schema(self):
        dr, truth = self.worker(self.paths[::-1], canonical=False, offset=5)
        for table in (dr, truth):
            self.assertNotIn("sample", table)
            self.assertEqual(table["source_file_id"].tolist(), [5, 6])
            self.assertEqual(table["Gen_energy"].tolist(), [2., 1.])

    def test_missing_requested_rec_and_basename_collision_are_rejected(self):
        _, products = load_hit_workflow_manifest(self.manifest)
        with self.assertRaisesRegex(ValueError, "missing"):
            match_hit_rec_inputs(products, self.paths[:1])
        wrong = self.root / "other" / "same.root"
        with self.assertRaisesRegex(ValueError, "unmapped"):
            match_hit_rec_inputs(products, [self.paths[0], str(wrong)])

    def test_duplicate_requested_rec_is_rejected(self):
        _, products = load_hit_workflow_manifest(self.manifest)
        with self.assertRaisesRegex(ValueError, "duplicate requested REC"):
            match_hit_rec_inputs(products, [self.paths[0], self.paths[0]])

    def test_ambiguous_rec_mapping_is_rejected_after_resolution(self):
        alias = self.root / "alias.root"
        alias.symlink_to(self.paths[0])
        self.data["products"][1]["rec"]["uri"] = alias.name
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "ambiguous workflow REC"):
            load_hit_workflow_manifest(self.manifest)

    def test_wrong_sample_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "manifest sample"):
            load_hit_workflow_manifest(self.manifest, expected_sample="W")

    def test_worker_rejects_rec_event_count_mismatch(self):
        entry = self.data["products"][0]
        entry["event_count"] = 2
        for field in ("rec", "direct_assignment", "ancestor_assignment"):
            entry[field]["event_count"] = 2
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "expected 2 REC events, found 1"):
            self.worker(self.paths)

    def test_wrapper_dry_run_uses_v2_and_invalid_v2_fails(self):
        command = [str(REPO / "scripts/analysis/run_hit_analysis.sh"),
                   "--workflow-manifest", str(self.manifest), "--output-root", str(self.root / "out"),
                   "--dry-run"]
        result = subprocess.run(command, cwd=self.root, text=True, capture_output=True, check=True)
        self.assertIn("--workflow-manifest", result.stdout)
        self.assertIn("--sample P8H", result.stdout)
        self.assertIn("Inputs: 2", result.stdout)
        self.data["association_contract"] = "invalid"
        self.write_manifest()
        result = subprocess.run(command, cwd=self.root, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported canonical association contract", result.stderr)
        self.assertNotIn("Command:", result.stdout)

    def test_smoke_validator_joins_v2_g_and_l_by_stable_identity(self):
        self.data["products"] = self.data["products"][:1]
        entry = self.data["products"][0]
        entry["direct_assignment"]["uri"] = "direct.parquet"
        entry["ancestor_assignment"]["uri"] = "ancestor.parquet"
        self.write_manifest()
        g, _ = self.worker(self.paths[:1])
        hit.save_dataframe(g, self.root, "association_results_full_dR")
        key = dict(source_file_id="000123", event_in_file=0, pfo_index=0)
        for name, row in (
            ("direct", dict(**key, source_file=self.paths[0], assigned_mc_index=0,
                            truthlink_status="assigned")),
            ("ancestor", dict(**key, sample="P8H", ancestor_mc_index=0,
                              ancestor_status="assigned")),
            ("golden", dict(event_in_file=0, pfo_index=0, G_mc_index=0,
                            G_mc_pdg=22, G_status="assigned")),
        ):
            pd.DataFrame([row]).to_parquet(self.root / f"{name}.parquet")
        output = self.root / "report.json"
        args = ["validate_hit_analysis_smoke", "--hit-manifest", str(self.manifest),
                "--workflow-manifest", str(self.manifest), "--result-dir", str(self.root),
                "--golden-g-pfo", str(self.root / "golden.parquet"), "--output", str(output)]
        with patch.object(sys, "argv", args), patch("builtins.print"), self.assertRaises(SystemExit) as exit:
            validate_hit_analysis_smoke.main()
        self.assertEqual(exit.exception.code, 0)
        report = json.loads(output.read_text())
        self.assertEqual(report["source_identity_mode"], "workflow_manifest_v2")
        self.assertEqual(report["stable_source_file_ids"], ["000123"])
        self.assertTrue(report["g_l_pfo_keys_compatible_after_manifest_mapping"])
