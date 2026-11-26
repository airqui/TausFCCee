"""Canonical FCC-tau manifest v2 validation.

This module validates metadata only. EDM4hep endpoint, weight, inverse-pair,
and producer checks are declared in the contract but remain runtime gates.
"""
from __future__ import annotations

import re
from typing import Any


PRODUCT_MANIFEST_SCHEMA = "fcc_tau_workflow_product_manifest_v2"
INPUT_MANIFEST_SCHEMA = "fcc_tau_input_manifest_v1"
CAMPAIGN_CONFIG_SCHEMA = "fcc_tau_campaign_config_v1"
ASSOCIATION_CONTRACT = "fcc_tau_association_v2"
CANONICAL_RELATION_PROFILE = "standard_reco_mc_truth_link_v1"
LEGACY_RELATION_PROFILE = "legacy_truthlink_v1"
DIRECT_ASSIGNMENT_VERSION = "truthlink_assignment_v1"
ANCESTOR_ASSIGNMENT_VERSION = "truthlink_ancestor_assignment_v1"
TRUTH_DEFINITION_VERSION = "selected_truth_v1"
EVENT_KEY_FIELDS = ["sample", "source_file_id", "event_in_file"]
RUNTIME_CHECKS = [
    "collection_presence",
    "valid_endpoints",
    "finite_weights",
    "inverse_consistency",
    "single_producer",
]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _relation(
    name: str,
    direction: str,
    from_collection: str,
    from_type: str,
    to_collection: str,
    to_type: str,
    *,
    required: bool = True,
    inverse_of: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "direction": direction,
        "from_collection": from_collection,
        "from_type": from_type,
        "to_collection": to_collection,
        "to_type": to_type,
        "required": required,
    }
    if inverse_of is not None:
        result["inverse_of"] = inverse_of
    return result


CANONICAL_RELATIONS = (
    _relation("RecoMCTruthLink", "pfo_to_mc", "PandoraPFOs", "edm4hep::ReconstructedParticle", "MCParticles", "edm4hep::MCParticle"),
    _relation("MCTruthRecoLink", "mc_to_pfo", "MCParticles", "edm4hep::MCParticle", "PandoraPFOs", "edm4hep::ReconstructedParticle", inverse_of="RecoMCTruthLink"),
    _relation("MarlinTrkTracksMCTruthLink", "track_to_mc", "MarlinTrkTracks", "edm4hep::Track", "MCParticles", "edm4hep::MCParticle"),
    _relation("MCTruthMarlinTrkTracksLink", "mc_to_track", "MCParticles", "edm4hep::MCParticle", "MarlinTrkTracks", "edm4hep::Track", inverse_of="MarlinTrkTracksMCTruthLink"),
    _relation("ClusterMCTruthLink", "cluster_to_mc", "PandoraClusters", "edm4hep::Cluster", "MCParticles", "edm4hep::MCParticle"),
    _relation("MCTruthClusterLink", "mc_to_cluster", "MCParticles", "edm4hep::MCParticle", "PandoraClusters", "edm4hep::Cluster", inverse_of="ClusterMCTruthLink"),
    _relation("CalohitMCTruthLink", "calorimeter_hit_to_mc", "CalorimeterHits", "edm4hep::CalorimeterHit", "MCParticles", "edm4hep::MCParticle"),
)

LEGACY_RELATIONS = (
    _relation("RecoMCTruthLinkTruthlinkV1", "pfo_to_mc", "PandoraPFOs", "edm4hep::ReconstructedParticle", "MCParticles", "edm4hep::MCParticle"),
    _relation("MCTruthRecoLinkTruthlinkV1", "mc_to_pfo", "MCParticles", "edm4hep::MCParticle", "PandoraPFOs", "edm4hep::ReconstructedParticle", inverse_of="RecoMCTruthLinkTruthlinkV1"),
    _relation("MarlinTrkTracksMCTruthLinkTruthlinkV1", "track_to_mc", "MarlinTrkTracks", "edm4hep::Track", "MCParticles", "edm4hep::MCParticle"),
    _relation("ClusterMCTruthLinkTruthlinkV1", "cluster_to_mc", "PandoraClusters", "edm4hep::Cluster", "MCParticles", "edm4hep::MCParticle"),
    _relation("MCTruthMarlinTrkTracksLinkTruthlinkV1", "mc_to_track", "MCParticles", "edm4hep::MCParticle", "MarlinTrkTracks", "edm4hep::Track", required=False, inverse_of="MarlinTrkTracksMCTruthLinkTruthlinkV1"),
    _relation("MCTruthClusterLinkTruthlinkV1", "mc_to_cluster", "MCParticles", "edm4hep::MCParticle", "PandoraClusters", "edm4hep::Cluster", required=False, inverse_of="ClusterMCTruthLinkTruthlinkV1"),
    _relation("CalohitMCTruthLinkTruthlinkV1", "calorimeter_hit_to_mc", "CalorimeterHits", "edm4hep::CalorimeterHit", "MCParticles", "edm4hep::MCParticle", required=False),
)


def _string(data: dict, field: str, context: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} requires non-empty {field}")
    return value


def _artifact(value: Any, context: str, *, provenance: bool) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a mapping")
    _string(value, "uri", context)
    _string(value, "format", context)
    if provenance:
        checksum = value.get("checksum")
        valid_checksum = (
            isinstance(checksum, dict)
            and checksum.get("algorithm") == "sha256"
            and isinstance(checksum.get("value"), str)
            and bool(_SHA256.fullmatch(checksum["value"]))
        )
        receipt = value.get("provenance_receipt")
        if not valid_checksum and not (isinstance(receipt, str) and receipt.strip()):
            raise ValueError(f"{context} requires a SHA256 checksum or provenance_receipt")
    return value


def _event_identity(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError("product manifest requires event_identity")
    if value.get("fields") != EVENT_KEY_FIELDS:
        raise ValueError(f"event_identity fields must be {EVENT_KEY_FIELDS}")
    if value.get("event_in_file_indexing") != "zero_based":
        raise ValueError("event_in_file indexing must be zero_based")
    if value.get("edm_event_header_independent") is not True:
        raise ValueError("event identity must be independent of EDM event-header numbers")


def _truth_relations(value: Any) -> tuple[str, tuple[dict[str, Any], ...]]:
    if not isinstance(value, dict):
        raise ValueError("product manifest requires truth_relations")
    profile = _string(value, "profile", "truth_relations")
    if value.get("producer") != "RecoMCTruthLinker":
        raise ValueError("truth_relations producer must be RecoMCTruthLinker")
    if value.get("full_reco_relation") is not True:
        raise ValueError("truth_relations requires full_reco_relation=true")
    if value.get("generation_mode") not in {"integrated_reconstruction", "validated_postprocessing", "historical_unknown"}:
        raise ValueError("truth_relations requires an explicit supported generation_mode")
    if value.get("runtime_checks_required") != RUNTIME_CHECKS:
        raise ValueError("truth_relations runtime_checks_required is incomplete")
    if profile == CANONICAL_RELATION_PROFILE:
        expected = CANONICAL_RELATIONS
        if value.get("primary_collection") != "RecoMCTruthLink":
            raise ValueError("canonical relation profile requires RecoMCTruthLink")
        if "compatibility_mode" in value:
            raise ValueError("canonical relation profile cannot declare legacy compatibility")
    elif profile == LEGACY_RELATION_PROFILE:
        expected = LEGACY_RELATIONS
        if value.get("primary_collection") != "RecoMCTruthLinkTruthlinkV1":
            raise ValueError("legacy relation profile requires explicit TruthlinkV1 primary collection")
        if value.get("compatibility_mode") != "historical_read_only":
            raise ValueError("legacy relation profile requires historical_read_only compatibility_mode")
    else:
        raise ValueError(f"unsupported truth relation profile: {profile}")
    declared = value.get("collections")
    if not isinstance(declared, list):
        raise ValueError("truth_relations requires collection declarations")
    by_name = {item.get("name"): item for item in declared if isinstance(item, dict)}
    if len(by_name) != len(declared):
        raise ValueError("truth relation declarations require unique names")
    for relation in expected:
        if relation["required"] and relation["name"] not in by_name:
            raise ValueError(f"missing required truth relation collection: {relation['name']}")
        if relation["name"] in by_name and by_name[relation["name"]] != relation:
            raise ValueError(f"inconsistent truth relation declaration: {relation['name']}")
    return profile, expected


def _final_product(entry: dict, sample: str, required_relations: set[str]) -> None:
    count = entry.get("event_count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("final product requires a non-negative integer event_count")
    _artifact(entry.get("input_artifact"), "input_artifact", provenance=True)
    rec = _artifact(entry.get("rec"), "rec", provenance=True)
    if rec.get("event_count") != count:
        raise ValueError("REC event_count metadata does not match product event_count")
    inventory = rec.get("collection_inventory")
    if not isinstance(inventory, list):
        raise ValueError("final REC requires collection_inventory")
    names: set[str] = set()
    for collection in inventory:
        if not isinstance(collection, dict):
            raise ValueError("REC collection inventory entries must be mappings")
        name = _string(collection, "name", "REC collection inventory entry")
        if name in names:
            raise ValueError(f"duplicate REC collection inventory entry: {name}")
        names.add(name)
        _string(collection, "collection_type", f"REC collection {name}")
        total = collection.get("total_entries")
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise ValueError(f"REC collection {name} requires non-negative total_entries")
    if missing := {"MCParticles", "PandoraPFOs"} - names:
        raise ValueError(f"REC collection inventory missing endpoint collections: {sorted(missing)}")
    if missing := required_relations - names:
        raise ValueError(f"REC collection inventory missing required truth relations: {sorted(missing)}")
    for field, version in (("direct_assignment", DIRECT_ASSIGNMENT_VERSION), ("ancestor_assignment", ANCESTOR_ASSIGNMENT_VERSION)):
        artifact = _artifact(entry.get(field), field, provenance=True)
        if artifact.get("definition_version") != version:
            raise ValueError(f"invalid {field} definition_version")
        if artifact.get("event_count") != count:
            raise ValueError(f"{field} event_count metadata does not match product event_count")
        if artifact.get("format") != "parquet":
            raise ValueError(f"{field} format must be parquet")
    if entry.get("truth_definition_version") != TRUTH_DEFINITION_VERSION:
        raise ValueError("invalid truth_definition_version")
    validation = entry.get("validation")
    if not isinstance(validation, dict) or validation.get("status") != "passed":
        raise ValueError("final product requires validation status passed")
    _string(validation, "receipt", "final product validation")
    if entry.get("sample") != sample:
        raise ValueError("product sample does not match manifest sample")


def validate_product_manifest_v2(data: dict) -> dict:
    if data.get("schema_version") != PRODUCT_MANIFEST_SCHEMA:
        raise ValueError("unsupported canonical product manifest schema")
    if data.get("association_contract") != ASSOCIATION_CONTRACT:
        raise ValueError("unsupported canonical association contract")
    status = data.get("manifest_status")
    if status not in {"intermediate", "final_validated"}:
        raise ValueError("product manifest requires manifest_status intermediate or final_validated")
    _string(data, "campaign_id", "product manifest")
    sample = _string(data, "sample", "product manifest")
    _event_identity(data.get("event_identity"))
    profile, relations = _truth_relations(data.get("truth_relations"))
    if profile == LEGACY_RELATION_PROFILE and data.get("manifest_purpose") != "historical_compatibility":
        raise ValueError("legacy relation profile is accepted only for historical_compatibility manifests")
    if profile == CANONICAL_RELATION_PROFILE and data.get("manifest_purpose") == "historical_compatibility":
        raise ValueError("canonical relation profile cannot be historical_compatibility")
    products = data.get("products")
    if not isinstance(products, list) or not products:
        raise ValueError("product manifest requires products")
    required_relations = {item["name"] for item in relations if item["required"]}
    seen_ids: set[str] = set()
    seen_uris: dict[str, str] = {}
    for entry in products:
        if not isinstance(entry, dict):
            raise ValueError("product entries must be mappings")
        source_id = _string(entry, "source_file_id", "product entry")
        if source_id in seen_ids:
            raise ValueError(f"duplicate source_file_id: {source_id}")
        seen_ids.add(source_id)
        if entry.get("sample") != sample:
            raise ValueError("product sample does not match manifest sample")
        artifact = entry.get("input_artifact")
        if artifact is not None:
            _artifact(artifact, "input_artifact", provenance=status == "final_validated")
            uri = artifact["uri"]
            if uri in seen_uris and seen_uris[uri] != source_id:
                raise ValueError(f"input URI assigned to multiple source_file_id values: {uri}")
            seen_uris[uri] = source_id
        if status == "final_validated":
            _final_product(entry, sample, required_relations)
    return data


def validate_input_manifest(data: dict) -> dict:
    if data.get("schema_version") != INPUT_MANIFEST_SCHEMA:
        raise ValueError("unsupported input manifest schema")
    _string(data, "campaign_id", "input manifest")
    _string(data, "sample", "input manifest")
    sources = data.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("input manifest requires sources")
    seen_ids: set[str] = set()
    seen_uris: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("input source entries must be mappings")
        source_id = _string(source, "source_file_id", "input source")
        if source_id in seen_ids:
            raise ValueError(f"duplicate source_file_id: {source_id}")
        seen_ids.add(source_id)
        artifact = _artifact(source, "input source", provenance=True)
        if artifact["uri"] in seen_uris:
            raise ValueError(f"duplicate input URI: {artifact['uri']}")
        seen_uris.add(artifact["uri"])
        count = source.get("event_count")
        if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 0):
            raise ValueError("input event_count must be a non-negative integer when known")
        if not isinstance(source.get("metadata"), dict):
            raise ValueError("input source requires metadata mapping")
    return data


def validate_campaign_config(data: dict) -> dict:
    if data.get("schema_version") != CAMPAIGN_CONFIG_SCHEMA:
        raise ValueError("unsupported campaign configuration schema")
    for field in ("campaign_id", "sample", "input_manifest"):
        _string(data, field, "campaign configuration")
    for section in ("software", "detector", "reconstruction", "outputs", "validation"):
        if not isinstance(data.get(section), dict) or not data[section]:
            raise ValueError(f"campaign configuration requires {section}")
    for field in ("key4hep_release", "ildconfig_commit"):
        _string(data["software"], field, "campaign software")
    for field in ("model", "geometry_version", "compact_file"):
        _string(data["detector"], field, "campaign detector")
    if data["reconstruction"].get("truth_relation_profile") != CANONICAL_RELATION_PROFILE:
        raise ValueError("new campaigns must use the canonical RecoMCTruthLink profile")
    if data["reconstruction"].get("truth_link_generation_mode") not in {
        "integrated_reconstruction", "validated_postprocessing",
    }:
        raise ValueError("campaign requires an explicit truth-link generation mode")
    checks = data["validation"].get("required_checks")
    if not isinstance(checks, list) or not checks:
        raise ValueError("campaign validation requires required_checks")
    return data
