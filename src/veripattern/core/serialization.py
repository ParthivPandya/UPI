"""Serialization, JSON Schema validation, JSON-LD, and W3C PROV-O export."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import jsonschema

from veripattern.core.models import PatternDefinition


def canonical_json_hash(data: Any) -> str:
    """Compute a deterministic SHA-256 hash of any JSON-serializable object."""
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def export_envelope_json_schema() -> dict[str, Any]:
    """Export formal JSON Schema (Draft 2020-12 compatible) for PatternDefinition."""
    schema = PatternDefinition.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://veripattern.org/schemas/pattern-envelope/1.0.0/schema.json"
    return schema


def validate_against_envelope_schema(payload: dict[str, Any]) -> None:
    """Validate a raw dictionary against the formal PatternDefinition JSON Schema."""
    schema = export_envelope_json_schema()
    jsonschema.validate(instance=payload, schema=schema)


def to_json_ld(pattern: PatternDefinition) -> dict[str, Any]:
    """Export a PatternDefinition as JSON-LD with Schema.org / PROV-O / UPI context."""
    return {
        "@context": {
            "@vocab": "https://veripattern.org/vocab#",
            "prov": "http://www.w3.org/ns/prov#",
            "schema": "https://schema.org/",
            "dcterms": "http://purl.org/dc/terms/",
        },
        "@id": f"urn:vp:pattern:{pattern.pattern_id}@{pattern.version}",
        "@type": ["PatternDefinition", "prov:Entity"],
        "schema:name": pattern.name,
        "schema:description": pattern.description,
        "schema:version": pattern.version,
        "dcterms:license": pattern.license,
        "dcterms:created": pattern.created_at.isoformat(),
        "patternFamily": pattern.pattern_family.value,
        "patternType": pattern.pattern_type,
        "domain": pattern.context.domain,
        "modality": pattern.context.modality.value,
        "verificationState": pattern.lifecycle.verification_state.value,
        "structure": pattern.structure.model_dump(mode="json"),
        "context": pattern.context.model_dump(mode="json"),
        "outcomes": pattern.outcomes.model_dump(mode="json"),
        "prov:wasAttributedTo": pattern.contributor,
        "prov:wasGeneratedBy": {
            "@type": "prov:Activity",
            "algorithmId": pattern.algorithm_id,
            "algorithmVersion": pattern.algorithm_version,
        },
    }


def to_prov_o(pattern: PatternDefinition) -> dict[str, Any]:
    """Export W3C PROV-O provenance graph (Entity, Activity, Agent) for a pattern."""
    pattern_uri = f"urn:vp:pattern:{pattern.pattern_id}@{pattern.version}"
    activity_uri = f"urn:vp:activity:discover:{pattern.pattern_id}:{pattern.algorithm_id}"
    agent_uri = f"urn:vp:agent:{pattern.contributor}"
    return {
        "prefix": {
            "prov": "http://www.w3.org/ns/prov#",
            "vp": "https://veripattern.org/vocab#",
        },
        "entity": {
            pattern_uri: {
                "prov:type": "vp:PatternDefinition",
                "vp:patternId": pattern.pattern_id,
                "vp:version": pattern.version,
                "vp:verificationState": pattern.lifecycle.verification_state.value,
                "vp:datasetRefs": pattern.evidence.dataset_refs,
            }
        },
        "activity": {
            activity_uri: {
                "prov:type": "vp:PatternDiscovery",
                "vp:algorithmId": pattern.algorithm_id,
                "vp:algorithmVersion": pattern.algorithm_version,
                "prov:startedAtTime": pattern.created_at.isoformat(),
            }
        },
        "agent": {
            agent_uri: {
                "prov:type": "prov:Agent",
                "vp:identifier": pattern.contributor,
            }
        },
        "wasGeneratedBy": {
            "_:gen1": {"prov:entity": pattern_uri, "prov:activity": activity_uri}
        },
        "wasAssociatedWith": {
            "_:assoc1": {"prov:activity": activity_uri, "prov:agent": agent_uri}
        },
        "wasDerivedFrom": {
            f"_:der{idx}": {"prov:generatedEntity": pattern_uri, "prov:usedEntity": f"urn:vp:dataset:{ds}"}
            for idx, ds in enumerate(pattern.evidence.dataset_refs)
        },
    }


def _ttl_escape(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def to_rdf_turtle(pattern: PatternDefinition) -> str:
    """Export PatternDefinition as W3C RDF Turtle (compatible with PROV-O, Schema.org, and SHACL validators)."""
    subj = f"<urn:vp:pattern:{pattern.pattern_id}@{pattern.version}>"
    lines = [
        "@prefix vp: <https://veripattern.org/vocab#> .",
        "@prefix prov: <http://www.w3.org/ns/prov#> .",
        "@prefix schema: <https://schema.org/> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
        "",
        f"{subj} a vp:PatternDefinition, prov:Entity ;",
        f'    schema:name "{_ttl_escape(pattern.name)}" ;',
        f'    schema:version "{_ttl_escape(pattern.version)}" ;',
        f'    vp:patternFamily "{pattern.pattern_family.value}" ;',
        f'    vp:patternType "{_ttl_escape(pattern.pattern_type)}" ;',
        f'    vp:domain "{_ttl_escape(pattern.context.domain)}" ;',
        f'    vp:modality "{pattern.context.modality.value}" ;',
        f'    vp:verificationState "{pattern.lifecycle.verification_state.value}" ;',
        f'    prov:wasAttributedTo "{_ttl_escape(pattern.contributor)}" .',
    ]
    return "\n".join(lines)


def to_shacl_turtle(pattern: PatternDefinition) -> str:
    """Generate a W3C SHACL NodeShape in Turtle constraining the pattern's domain, modality, and required attributes."""
    shape_uri = f"<urn:vp:shape:{pattern.pattern_id}>"
    lines = [
        "@prefix sh: <http://www.w3.org/ns/shacl#> .",
        "@prefix vp: <https://veripattern.org/vocab#> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
        "",
        f"{shape_uri} a sh:NodeShape ;",
        "    sh:targetClass vp:PatternDefinition ;",
        "    sh:property [",
        "        sh:path vp:domain ;",
        f'        sh:hasValue "{_ttl_escape(pattern.context.domain)}" ;',
        "        sh:minCount 1 ;",
        "    ] ;",
        "    sh:property [",
        "        sh:path vp:modality ;",
        f'        sh:hasValue "{pattern.context.modality.value}" ;',
        "        sh:minCount 1 ;",
        "    ] .",
    ]
    return "\n".join(lines)


def validate_shacl_optional(pattern: PatternDefinition) -> tuple[bool, str]:
    """Validate RDF Turtle against SHACL shape if `rdflib` and `pyshacl` are installed; otherwise lightweight check."""
    rdf_ttl = to_rdf_turtle(pattern)
    shacl_ttl = to_shacl_turtle(pattern)
    try:
        import rdflib  # type: ignore
        from pyshacl import validate  # type: ignore

        dg = rdflib.Graph().parse(data=rdf_ttl, format="turtle")
        sg = rdflib.Graph().parse(data=shacl_ttl, format="turtle")
        conforms, _, report = validate(dg, shacl_graph=sg)
        return bool(conforms), str(report)
    except ImportError:
        ok = ("vp:domain" in rdf_ttl) and ("sh:NodeShape" in shacl_ttl)
        return ok, "Lightweight structural SHACL check passed (install rdflib+pyshacl for full SPARQL SHACL)."
