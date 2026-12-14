"""FastAPI REST API with fail-closed auth, strict RBAC, SQL-level tenant isolation, streamed size limits, and replication endpoints."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from veripattern._version import __version__
from veripattern.core.models import (
    EvaluationRequest,
    EvidenceBundle,
    EvidenceClassification,
    EvidencePolarity,
    Modality,
    PatternDefinition,
    PatternPack,
    ReplicationEvidence,
    VisibilityTier,
)
from veripattern.core.serialization import export_envelope_json_schema
from veripattern.sdk.engine import PatternEngine


class AuthContext(BaseModel):
    role: str
    tenant_id: str = "default"


class DiscoverRequest(BaseModel):
    data: Any
    modality: Modality = Modality.TABULAR
    domain: str = "general"
    source_id: str = ""
    algorithms: list[str] | None = None
    register_candidates: bool = True


class SearchRequest(BaseModel):
    query: dict[str, Any] | str
    matching: str = "hybrid"
    domain: str = "general"
    top_k: int = 10


class ContradictionRequest(BaseModel):
    pattern_a_id: str
    pattern_b_id: str


class ComposeRequest(BaseModel):
    pattern_ids: list[str]
    grammar: str | None = None
    name: str | None = None
    order_support_ratio: float | None = None


class ScanOccurrencesRequest(BaseModel):
    pattern_id: str
    data: Any
    modality: Modality = Modality.TABULAR
    domain: str = "general"


class APIEvaluationRequest(EvaluationRequest):
    """REST payload for pattern evaluation with optional dataset payload or replication declaration."""

    data: Any = None
    modality: Modality = Modality.TABULAR
    domain: str | None = None


class APIReplicationRequest(BaseModel):
    """REST payload for submitting independent replication evidence (with optional inline data or summary stats)."""

    replication: ReplicationEvidence
    data: Any = None
    modality: Modality = Modality.TABULAR
    domain: str | None = None
    polarity: EvidencePolarity = EvidencePolarity.POSITIVE
    sample_count: int = Field(default=0, ge=0)
    positive_matches: int = Field(default=0, ge=0)
    negative_matches: int = Field(default=0, ge=0)
    effect_size: float | None = None
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    methodology: str = "independent_replication"
    evidence_classification: EvidenceClassification = EvidenceClassification.OBSERVATIONAL_ASSOCIATION
    notes: str = ""


class ApplicabilityCheckRequest(BaseModel):
    domain: str | None = None
    modality: Modality | None = None
    features: list[str] | None = None
    observation: dict[str, Any] | None = None
    sample_count: int | None = None


def create_app(
    engine: PatternEngine | None = None,
    *,
    api_keys: dict[str, str | dict[str, str]] | None = None,
    allow_unauthenticated_local: bool = False,
    require_signed_packs: bool = True,
    trusted_key_pems: list[bytes | str] | None = None,
    trusted_publishers: dict[str, bytes | str] | None = None,
    rate_limit_per_min: int = 120,
    max_request_bytes: int = 2_000_000,
    max_rate_limit_keys: int = 10_000,
) -> FastAPI:
    """
    Create a configured FastAPI application wrapping a PatternEngine.
    Fails closed when `api_keys` is omitted unless `allow_unauthenticated_local=True` is explicitly set.
    """
    eng = engine or PatternEngine(":memory:")
    for pem in trusted_key_pems or []:
        pem_bytes = pem.encode("utf-8") if isinstance(pem, str) else pem
        eng.packs.trusted_keys.register_key(pem_bytes)
    for pub_id, pem in (trusted_publishers or {}).items():
        pem_bytes = pem.encode("utf-8") if isinstance(pem, str) else pem
        eng.packs.trusted_keys.register_publisher(pub_id, pem_bytes)

    key_roles = api_keys or {}
    req_timestamps: OrderedDict[str, list[float]] = OrderedDict()

    app = FastAPI(
        title="VeriPattern (formerly UPI) API",
        version=__version__,
        description="Model-agnostic, LLM-independent API for discovering, validating, exchanging, and reusing machine-discovered patterns.",
    )

    @app.middleware("http")
    async def enforce_request_size(request: Request, call_next: Any) -> Any:
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_request_bytes:
            return Response(content='{"detail":"Payload too large"}', status_code=413, media_type="application/json")
        if request.method in ("POST", "PUT", "PATCH"):
            total = 0
            chunks: list[bytes] = []
            async for chunk in request.stream():
                total += len(chunk)
                if total > max_request_bytes:
                    return Response(content='{"detail":"Payload too large"}', status_code=413, media_type="application/json")
                chunks.append(chunk)
            request._body = b"".join(chunks)
        return await call_next(request)

    def require_auth(request: Request, x_api_key: str | None = Header(default=None)) -> AuthContext:
        client_id = x_api_key or (request.client.host if request.client else "local")
        now = time.time()
        window = [t for t in req_timestamps.get(client_id, []) if now - t < 60.0]
        if len(window) >= rate_limit_per_min:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded.")
        window.append(now)
        req_timestamps[client_id] = window
        req_timestamps.move_to_end(client_id)
        while len(req_timestamps) > max_rate_limit_keys:
            req_timestamps.popitem(last=False)

        if not key_roles:
            if not allow_unauthenticated_local:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Server configured fail-closed: provide api_keys or explicit allow_unauthenticated_local=True.",
                )
            return AuthContext(role="local-admin", tenant_id="default")

        if not x_api_key:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing X-API-Key header.")
        hashed = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
        entry = key_roles.get(hashed)
        if not entry:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key.")
        if isinstance(entry, dict):
            return AuthContext(role=entry.get("role", "reader"), tenant_id=entry.get("tenant_id", "default"))
        return AuthContext(role=entry, tenant_id="default")

    def _viewer_tenant(auth: AuthContext) -> str | None:
        return None if auth.role in ("admin", "local-admin") else auth.tenant_id

    def _can_access(pat: PatternDefinition, auth: AuthContext) -> bool:
        if auth.role in ("admin", "local-admin"):
            return True
        if pat.visibility == VisibilityTier.PUBLIC:
            return True
        return pat.tenant_id == auth.tenant_id

    def _require_writer(auth: AuthContext) -> None:
        if auth.role not in ("admin", "local-admin", "maintainer", "contributor"):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Role '{auth.role}' is read-only.")

    def _require_maintainer(auth: AuthContext) -> None:
        if auth.role not in ("admin", "local-admin", "maintainer"):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Role '{auth.role}' lacks maintainer permission.")

    def _require_admin(auth: AuthContext) -> None:
        if auth.role not in ("admin", "local-admin"):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required.")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "veripattern-engine", "version": __version__}

    @app.get("/schema/envelope")
    def envelope_schema() -> dict[str, Any]:
        return export_envelope_json_schema()

    @app.get("/patterns")
    def list_patterns(
        domain: str | None = None,
        modality: str | None = None,
        verification_state: str | None = None,
        limit: int = 100,
        offset: int = 0,
        auth: AuthContext = Depends(require_auth),
    ) -> list[dict[str, Any]]:
        pats = eng.list_patterns(
            domain=domain,
            modality=modality,
            verification_state=verification_state,
            viewer_tenant_id=_viewer_tenant(auth),
            limit=limit,
            offset=offset,
        )
        return [p.model_dump(mode="json") for p in pats if _can_access(p, auth)]

    @app.post("/patterns", status_code=status.HTTP_201_CREATED)
    def register_pattern(pattern: PatternDefinition, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        _require_writer(auth)
        pattern.tenant_id = auth.tenant_id
        saved = eng.register(pattern)
        return saved.model_dump(mode="json")

    @app.get("/patterns/{pattern_id}")
    def get_pattern(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return pat.model_dump(mode="json")

    @app.get("/patterns/{pattern_id}/versions")
    def get_pattern_versions(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return [v.model_dump(mode="json") for v in eng.list_versions(pattern_id)]

    @app.get("/patterns/{pattern_id}/explain")
    def explain_pattern(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return eng.explain(pattern_id).model_dump(mode="json")

    @app.get("/patterns/{pattern_id}/scorecard")
    @app.get("/v1/patterns/{pattern_id}/scorecard")
    def pattern_scorecard(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return eng.scorecard(pattern_id).model_dump(mode="json")

    @app.get("/patterns/{pattern_id}/evidence")
    @app.get("/v1/patterns/{pattern_id}/evidence")
    def pattern_evidence(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return [e.model_dump(mode="json") for e in eng.storage.list_evidence(pattern_id)]

    @app.post("/v1/patterns/{pattern_id}/applicability")
    def pattern_applicability(
        pattern_id: str,
        req: ApplicabilityCheckRequest,
        auth: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        app_rep = eng.check_applicability(
            pattern_id,
            domain=req.domain,
            modality=req.modality,
            features=req.features,
            observation=req.observation,
            sample_count=req.sample_count,
        )
        compat_rep = eng.check_detector_compatibility(
            pattern_id,
            target_modality=req.modality,
            available_features=req.features,
        )
        return {"applicability": app_rep.model_dump(mode="json"), "detector_compatibility": compat_rep.model_dump(mode="json")}

    @app.get("/patterns/{pattern_id}/jsonld")
    def export_jsonld(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return eng.export_json_ld(pattern_id)

    @app.get("/patterns/{pattern_id}/provo")
    def export_provo(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return eng.export_prov_o(pattern_id)

    @app.get("/patterns/{pattern_id}/turtle")
    def export_turtle(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> Response:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return Response(content=eng.export_rdf_turtle(pattern_id), media_type="text/turtle")

    @app.get("/patterns/{pattern_id}/shacl")
    def export_shacl(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> Response:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        return Response(content=eng.export_shacl_turtle(pattern_id), media_type="text/turtle")

    @app.post("/occurrences/scan")
    def scan_occurrences(req: ScanOccurrencesRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        _require_writer(auth)
        pat = eng.get_pattern(req.pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        ds = eng.ingest(req.data, modality=req.modality, domain=req.domain)
        occs = eng.find_occurrences(req.pattern_id, ds)
        return {
            "pattern_id": req.pattern_id,
            "found_count": len(occs),
            "occurrences": [o.model_dump(mode="json") for o in occs],
        }

    @app.get("/packs")
    def list_packs(auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        visible = []
        for pack in eng.storage.list_packs():
            if all(_can_access(pat, auth) for pat in pack.patterns):
                visible.append(pack.model_dump(mode="json"))
        return visible

    @app.get("/packs/{pack_id}/{version}")
    def get_pack(pack_id: str, version: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pack = eng.storage.get_pack(pack_id, version=None if version == "latest" else version)
        if not pack or not all(_can_access(pat, auth) for pat in pack.patterns):
            raise HTTPException(status_code=404, detail="Pack not found.")
        return pack.model_dump(mode="json")

    @app.post("/packs", status_code=status.HTTP_201_CREATED)
    def install_pack_endpoint(pack: PatternPack, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        _require_maintainer(auth)
        for pat in pack.patterns:
            if pat.visibility != VisibilityTier.PUBLIC and pat.tenant_id == "default":
                pat.tenant_id = auth.tenant_id
            elif pat.visibility != VisibilityTier.PUBLIC and pat.tenant_id != auth.tenant_id and auth.role not in ("admin", "local-admin"):
                raise HTTPException(status_code=403, detail="Cannot install private pack belonging to another tenant.")
        try:
            cnt = eng.packs.install_pack(
                pack,
                eng.storage,
                require_signature=require_signed_packs,
                allow_unsigned_local=not require_signed_packs,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"pack_id": pack.pack_id, "version": pack.version, "installed_patterns": cnt}

    @app.post("/discover")
    def discover(req: DiscoverRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        _require_writer(auth)
        ds = eng.ingest(req.data, modality=req.modality, domain=req.domain, source_id=req.source_id)
        cands = eng.discover(ds, algorithms=req.algorithms)
        if req.register_candidates:
            for c in cands:
                c.pattern.tenant_id = auth.tenant_id
                eng.register(c)
        return {
            "dataset_id": ds.dataset_id,
            "dataset_hash": ds.dataset_hash,
            "discovered_count": len(cands),
            "patterns": [c.pattern.model_dump(mode="json") for c in cands],
        }

    @app.post("/evaluate/{pattern_id}")
    @app.post("/v1/patterns/{pattern_id}/evaluations")
    def evaluate_pattern(
        pattern_id: str,
        req: APIEvaluationRequest | None = None,
        auth: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        _require_writer(auth)
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        ds = None
        if req is not None and req.data is not None:
            ds = eng.ingest(
                req.data,
                modality=req.modality,
                domain=req.domain or pat.context.domain,
                dataset_id=req.dataset_id,
                source_id=req.source_id,
            )
        rec = eng.evaluate(pat, dataset=ds, request=req)
        return rec.model_dump(mode="json")

    @app.post("/v1/patterns/{pattern_id}/replications", status_code=status.HTTP_201_CREATED)
    def submit_replication(
        pattern_id: str,
        req: APIReplicationRequest,
        auth: AuthContext = Depends(require_auth),
    ) -> dict[str, Any]:
        _require_writer(auth)
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        rep = req.replication
        ds = None
        if req.data is not None:
            ds = eng.ingest(
                req.data,
                modality=req.modality,
                domain=req.domain or pat.context.domain,
                dataset_id=rep.dataset_id,
                source_id=rep.source_id,
            )
        if req.sample_count > 0 or req.effect_size is not None or req.p_value is not None:
            bundle = EvidenceBundle(
                pattern_id=pattern_id,
                pattern_version=pat.version,
                polarity=req.polarity,
                dataset_id=rep.dataset_id,
                dataset_hash=ds.dataset_hash if ds else rep.dataset_hash,
                source_id=rep.source_id,
                is_independent_replication=rep.is_independent_replication,
                cohort_id=rep.cohort_id,
                collection_period=rep.collection_period,
                independence_method=rep.independence_method,
                independence_justification=rep.independence_justification,
                shared_sample_overlap_ratio=float(rep.sample_overlap_ratio or 0.0),
                evaluation_conditions=rep.evaluation_conditions,
                sample_count=req.sample_count,
                positive_matches=req.positive_matches,
                negative_matches=req.negative_matches,
                effect_size=req.effect_size,
                p_value=req.p_value,
                methodology=req.methodology,
                evidence_classification=req.evidence_classification,
                notes=req.notes,
            )
            eng.add_evidence(bundle)
        rec = eng.evaluate(pat, dataset=ds, replication=rep)
        return rec.model_dump(mode="json")

    @app.post("/search")
    def search_patterns(req: SearchRequest, auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        matches = eng.search(
            req.query,
            matching=req.matching,
            domain=req.domain,
            viewer_tenant_id=_viewer_tenant(auth),
            top_k=req.top_k,
        )
        return [m.model_dump(mode="json") for m in matches if _can_access(m.pattern, auth)]

    @app.post("/contradictions")
    def check_contradiction(req: ContradictionRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        _require_writer(auth)
        pa = eng.get_pattern(req.pattern_a_id)
        pb = eng.get_pattern(req.pattern_b_id)
        if not pa or not pb or not _can_access(pa, auth) or not _can_access(pb, auth):
            raise HTTPException(status_code=404, detail="One or both patterns not found.")
        return eng.analyze_contradiction(req.pattern_a_id, req.pattern_b_id).model_dump(mode="json")

    @app.post("/compose")
    def compose_patterns(req: ComposeRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        _require_writer(auth)
        pats = [eng.get_pattern(pid) for pid in req.pattern_ids]
        if any(p is None or not _can_access(p, auth) for p in pats):
            raise HTTPException(status_code=404, detail="One or more patterns not found or inaccessible.")
        try:
            res = eng.compose(
                req.pattern_ids,
                grammar=req.grammar,
                name=req.name,
                order_support_ratio=req.order_support_ratio,
                persist=False,
            )
            res.composed_pattern.tenant_id = auth.tenant_id
            if any(p is not None and p.visibility != VisibilityTier.PUBLIC for p in pats):
                res.composed_pattern.visibility = VisibilityTier.PRIVATE
            eng.register(res.composed_pattern)
            return res.model_dump(mode="json")
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/audit-logs")
    def audit_logs(limit: int = 50, auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        _require_admin(auth)
        return eng.storage.list_audit_logs(limit=limit)

    return app
