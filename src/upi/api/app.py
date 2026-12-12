"""FastAPI REST API with OpenAPI docs, optional API-key RBAC, rate limiting, and audit logging."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from pydantic import BaseModel

from upi.core.models import Modality, PatternDefinition, PatternPack, VisibilityTier
from upi.core.serialization import export_envelope_json_schema
from upi.sdk.engine import PatternEngine


class AuthContext(BaseModel):
    role: str
    tenant_id: str = "default"


class DiscoverRequest(BaseModel):
    data: Any
    modality: Modality = Modality.TABULAR
    domain: str = "general"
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


def create_app(
    engine: PatternEngine | None = None,
    *,
    api_keys: dict[str, str | dict[str, str]] | None = None,  # sha256(key) -> role OR {"role": ..., "tenant_id": ...}
    rate_limit_per_min: int = 120,
) -> FastAPI:
    """Create a configured FastAPI application wrapping a PatternEngine with RBAC and tenant isolation."""
    eng = engine or PatternEngine(":memory:")
    key_roles = api_keys or {}
    req_timestamps: dict[str, list[float]] = defaultdict(list)

    app = FastAPI(
        title="Universal Pattern Intelligence (UPI) API",
        version="0.1.0",
        description="Model-agnostic, LLM-independent API for discovering, validating, exchanging, and reusing machine-discovered patterns.",
    )

    def require_auth(request: Request, x_api_key: str | None = Header(default=None)) -> AuthContext:
        # Rate limiting per client IP / key
        client_id = x_api_key or (request.client.host if request.client else "local")
        now = time.time()
        window = [t for t in req_timestamps[client_id] if now - t < 60.0]
        if len(window) >= rate_limit_per_min:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded.")
        window.append(now)
        req_timestamps[client_id] = window

        if not key_roles:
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

    def _can_access(pat: PatternDefinition, auth: AuthContext) -> bool:
        if auth.role in ("admin", "local-admin"):
            return True
        if pat.visibility == VisibilityTier.PUBLIC:
            return True
        return pat.tenant_id == auth.tenant_id

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "upi-engine", "version": "0.1.0"}

    @app.get("/schema/envelope")
    def envelope_schema() -> dict[str, Any]:
        return export_envelope_json_schema()

    @app.get("/patterns")
    def list_patterns(
        domain: str | None = None,
        modality: str | None = None,
        verification_state: str | None = None,
        limit: int = 100,
        auth: AuthContext = Depends(require_auth),
    ) -> list[dict[str, Any]]:
        pats = eng.list_patterns(domain=domain, modality=modality, verification_state=verification_state, limit=limit)
        return [p.model_dump(mode="json") for p in pats if _can_access(p, auth)]

    @app.post("/patterns", status_code=status.HTTP_201_CREATED)
    def register_pattern(pattern: PatternDefinition, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        if auth.role == "reader":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Reader role cannot write patterns.")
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
        pat = eng.get_pattern(req.pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        ds = eng.ingest(req.data, modality=req.modality, domain=req.domain)
        occs = eng.find_occurrences(req.pattern_id, ds)
        return {"pattern_id": req.pattern_id, "found_count": len(occs), "occurrences": [o.model_dump(mode="json") for o in occs]}

    @app.get("/packs")
    def list_packs(auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        return [p.model_dump(mode="json") for p in eng.storage.list_packs()]

    @app.post("/packs", status_code=status.HTTP_201_CREATED)
    def install_pack_endpoint(pack: PatternPack, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        if auth.role == "reader":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Reader role cannot install packs.")
        try:
            cnt = eng.packs.install_pack(pack, eng.storage)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"pack_id": pack.pack_id, "version": pack.version, "installed_patterns": cnt}

    @app.post("/discover")
    def discover(req: DiscoverRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        if auth.role == "reader":
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Reader role cannot trigger discovery.")
        ds = eng.ingest(req.data, modality=req.modality, domain=req.domain)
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
    def evaluate_pattern(pattern_id: str, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        pat = eng.get_pattern(pattern_id)
        if not pat or not _can_access(pat, auth):
            raise HTTPException(status_code=404, detail="Pattern not found.")
        rec = eng.evaluate(pat)
        return rec.model_dump(mode="json")

    @app.post("/search")
    def search_patterns(req: SearchRequest, auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        matches = eng.search(req.query, matching=req.matching, domain=req.domain, top_k=req.top_k)
        return [m.model_dump(mode="json") for m in matches if _can_access(m.pattern, auth)]

    @app.post("/contradictions")
    def check_contradiction(req: ContradictionRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        try:
            return eng.analyze_contradiction(req.pattern_a_id, req.pattern_b_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/compose")
    def compose_patterns(req: ComposeRequest, auth: AuthContext = Depends(require_auth)) -> dict[str, Any]:
        try:
            return eng.compose(
                req.pattern_ids,
                grammar=req.grammar,
                name=req.name,
                order_support_ratio=req.order_support_ratio,
            ).model_dump(mode="json")
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/audit-logs")
    def audit_logs(limit: int = 50, auth: AuthContext = Depends(require_auth)) -> list[dict[str, Any]]:
        return eng.storage.list_audit_logs(limit=limit)

    return app
