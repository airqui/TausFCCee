"""Resolve HitAnalysis REC identities at the input boundary."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

from modules.fcc_workflow_interface import PRODUCT_MANIFEST_SCHEMA, load_product_manifest


def manifest_local_path(manifest: Path, uri: str) -> Path:
    """Resolve a local artifact path relative to the manifest, following symlinks."""
    expanded = os.path.expandvars(uri)
    if "$" in expanded or urlsplit(expanded).scheme or any(c in expanded for c in "\r\n"):
        raise ValueError(f"unsupported local workflow artifact path: {uri!r}")
    return (manifest.resolve().parent / expanded).resolve()


def load_hit_workflow_manifest(manifest: Path, expected_sample: str | None = None) -> tuple[str, dict]:
    data = load_product_manifest(manifest)
    if data["schema_version"] != PRODUCT_MANIFEST_SCHEMA or data["manifest_status"] != "final_validated":
        raise ValueError("HitAnalysis requires a final_validated V2 workflow manifest")
    sample = data["sample"]
    if expected_sample is not None and sample != expected_sample:
        raise ValueError(f"workflow manifest sample {sample!r} does not match {expected_sample!r}")
    products = {}
    for entry in data["products"]:
        rec = str(manifest_local_path(manifest, entry["rec"]["uri"]))
        if rec in products:
            raise ValueError(f"ambiguous workflow REC mapping for {rec}")
        products[rec] = entry
    return sample, products


def match_hit_rec_inputs(products: dict, requested: list[str] | None = None) -> list[str]:
    """Validate the entire requested REC set and preserve its processing order."""
    paths = list(products) if requested is None else [str(Path(path).resolve()) for path in requested]
    unique = set(paths)
    if len(unique) != len(paths):
        raise ValueError("duplicate requested REC path")
    if unique != products.keys():
        raise ValueError(
            "requested REC files do not match workflow manifest "
            f"(unmapped: {sorted(unique - products.keys())}, "
            f"missing: {sorted(products.keys() - unique)})"
        )
    return paths


def worker_source_identities(products: dict) -> dict[str, tuple[str, int, int]]:
    """Carry stable IDs and counts alongside a run-local integer file number."""
    ranks = {source_id: index for index, source_id in enumerate(
        sorted(entry["source_file_id"] for entry in products.values())
    )}
    return {
        rec: (entry["source_file_id"], ranks[entry["source_file_id"]], entry["event_count"])
        for rec, entry in products.items()
    }
