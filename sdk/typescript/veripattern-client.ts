/**
 * Full-featured typed TypeScript SDK client for the VeriPattern (formerly UPI) REST API.
 * Written cleanly for both `tsc` compilation and Node.js native `--experimental-strip-types`.
 */

export interface VeriPatternRecord {
  pattern_id: string;
  name: string;
  pattern_family: string;
  pattern_type: string;
  version: string;
  visibility?: string;
  tenant_id?: string;
  context: { domain: string; modality: string };
  lifecycle: { verification_state: string; discovery_state: string; evaluation_state?: string };
}

export interface DiscoverResponse {
  dataset_id: string;
  dataset_hash: string;
  discovered_count: number;
  patterns: VeriPatternRecord[];
}

export interface SearchMatch {
  pattern: VeriPatternRecord;
  strategy: string;
  score: number;
  classification: string;
  applicable: boolean;
  reasons: string[];
  warnings: string[];
}

export interface EvaluationRecordResponse {
  evaluation_id: string;
  pattern_id: string;
  pattern_version: string;
  dataset_id: string;
  dataset_hash: string;
  is_eligible: boolean;
  passed_gates: string[];
  failed_gates: string[];
  metrics: Record<string, number>;
  leakage_checks: Record<string, boolean>;
  overlap_status: string;
  fingerprint_method: string;
  fingerprint_coverage: number;
  replication_status: string;
  meta_analysis: Record<string, unknown>;
}

export interface ReplicationEvidencePayload {
  dataset_id: string;
  dataset_hash?: string;
  source_id?: string;
  cohort_id?: string;
  collection_period?: string;
  sample_overlap_ratio?: number;
  independence_method?: "none" | "self_declared" | "verified_cohort" | "verified_split_archive" | "external_audit";
  independence_justification?: string;
  is_independent_replication: boolean;
  evaluation_conditions?: Record<string, unknown>;
}

export interface EvaluationRequestPayload {
  dataset_id?: string;
  replication?: ReplicationEvidencePayload;
  is_independent_replication?: boolean;
  shared_sample_overlap_ratio?: number;
  source_id?: string;
  cohort_id?: string;
  correction_method?: "benjamini_hochberg" | "bonferroni";
  hypothesis_count?: number;
  data?: unknown;
  modality?: string;
  domain?: string;
  seed?: number;
}

export interface ApplicabilityCheckResponse {
  applicability: {
    pattern_id: string;
    target_domain: string;
    target_modality: string;
    applicable: boolean;
    coverage_score: number;
    domain_match: boolean;
    modality_match: boolean;
    sample_size_sufficient: boolean;
    missing_features: string[];
    warnings: string[];
    recommendation: string;
  };
  detector_compatibility: {
    pattern_id: string;
    algorithm_id: string;
    compatible: boolean;
    missing_features: string[];
    schema_issues: string[];
    warnings: string[];
  };
}

export interface OccurrenceScanResponse {
  pattern_id: string;
  found_count: number;
  occurrences: Array<{
    occurrence_id: string;
    pattern_id: string;
    dataset_id: string;
    match_score: number;
    location: Record<string, unknown>;
  }>;
}

export interface ContradictionAnalysisResponse {
  pattern_a_id: string;
  pattern_b_id: string;
  classification: string;
  is_contradiction: boolean;
  explanation: string;
  recommended_action: string;
}

export interface CompositionResponse {
  composed_pattern: VeriPatternRecord;
  grammar: string;
  order_supported: boolean;
  warnings: string[];
}

export interface PatternScorecard {
  pattern_id: string;
  name: string;
  version: string;
  verification_state: string;
  evidence_classification: string;
  unique_datasets: number;
  unique_dataset_hashes: number;
  independent_replications: number;
  positive_evidence_count: number;
  negative_evidence_count: number;
  boundary_evidence_count: number;
  contradictory_evidence_count: number;
  latest_raw_p_value?: number | null;
  latest_adjusted_p_value?: number | null;
  latest_effect_size?: number | null;
  failed_gates: string[];
  known_limitations: string[];
}

export interface VeriPatternClientOptions {
  apiKey?: string;
  timeoutMs?: number;
  retries?: number;
  apiVersion?: string;
}

export class VeriPatternError extends Error {
  status: number;
  endpoint: string;
  detail: string;

  constructor(status: number, endpoint: string, detail: string) {
    super(`UPI API error ${status} on ${endpoint}: ${detail}`);
    this.name = "VeriPatternError";
    this.status = status;
    this.endpoint = endpoint;
    this.detail = detail;
  }
}

export class VeriPatternClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private readonly retries: number;
  private readonly apiVersion: string;

  constructor(baseUrl: string, apiKeyOrOptions?: string | VeriPatternClientOptions) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    if (typeof apiKeyOrOptions === "string") {
      this.apiKey = apiKeyOrOptions;
      this.timeoutMs = 15000;
      this.retries = 2;
      this.apiVersion = "v1";
    } else {
      const opts = apiKeyOrOptions ?? {};
      this.apiKey = opts.apiKey;
      this.timeoutMs = opts.timeoutMs ?? 15000;
      this.retries = opts.retries ?? 2;
      this.apiVersion = opts.apiVersion ?? "v1";
    }
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { "Content-Type": "application/json" };
    if (this.apiKey) h["X-API-Key"] = this.apiKey;
    return h;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    let lastErr: unknown;
    const isIdempotent = !init.method || init.method === "GET";
    const maxAttempts = isIdempotent ? this.retries + 1 : 1;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const res = await fetch(`${this.baseUrl}${path}`, {
          ...init,
          headers: { ...this.headers(), ...(init.headers as Record<string, string> | undefined) },
          signal: init.signal ?? controller.signal,
        });
        if (!res.ok) {
          const text = await res.text();
          let detail = text;
          try {
            const parsed = JSON.parse(text);
            if (parsed && typeof parsed.detail === "string") detail = parsed.detail;
          } catch {
            // keep raw text
          }
          const retryable = isIdempotent && [429, 502, 503, 504].includes(res.status);
          if (retryable && attempt + 1 < maxAttempts) continue;
          throw new VeriPatternError(res.status, path, detail);
        }
        return (await res.json()) as T;
      } catch (err) {
        lastErr = err;
        if (err instanceof VeriPatternError || attempt + 1 >= maxAttempts) throw err;
      } finally {
        clearTimeout(timer);
      }
    }
    throw lastErr;
  }

  async health(): Promise<{ status: string; service: string; version: string }> {
    return this.request("/health");
  }

  async listPatterns(params?: {
    domain?: string;
    modality?: string;
    verification_state?: string;
    limit?: number;
    offset?: number;
  }): Promise<VeriPatternRecord[]> {
    const qs = new URLSearchParams();
    if (params?.domain) qs.set("domain", params.domain);
    if (params?.modality) qs.set("modality", params.modality);
    if (params?.verification_state) qs.set("verification_state", params.verification_state);
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    if (params?.offset !== undefined) qs.set("offset", String(params.offset));
    const q = qs.toString() ? `?${qs.toString()}` : "";
    return this.request(`/patterns${q}`);
  }

  async registerPattern(pattern: Partial<VeriPatternRecord> & Record<string, unknown>): Promise<VeriPatternRecord> {
    return this.request("/patterns", { method: "POST", body: JSON.stringify(pattern) });
  }

  async getPattern(patternId: string): Promise<VeriPatternRecord> {
    return this.request(`/patterns/${encodeURIComponent(patternId)}`);
  }

  async explainPattern(patternId: string): Promise<Record<string, unknown>> {
    return this.request(`/patterns/${encodeURIComponent(patternId)}/explain`);
  }

  async getScorecard(patternId: string): Promise<PatternScorecard> {
    return this.request(`/${this.apiVersion}/patterns/${encodeURIComponent(patternId)}/scorecard`);
  }

  async getEvidence(patternId: string): Promise<Record<string, unknown>[]> {
    return this.request(`/${this.apiVersion}/patterns/${encodeURIComponent(patternId)}/evidence`);
  }

  async discover(data: unknown, modality = "tabular", domain = "general", sourceId = ""): Promise<DiscoverResponse> {
    return this.request("/discover", {
      method: "POST",
      body: JSON.stringify({ data, modality, domain, source_id: sourceId }),
    });
  }

  async evaluatePattern(patternId: string, req: EvaluationRequestPayload): Promise<EvaluationRecordResponse> {
    return this.request(`/${this.apiVersion}/patterns/${encodeURIComponent(patternId)}/evaluations`, {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async submitReplication(
    patternId: string,
    payload: {
      replication: ReplicationEvidencePayload;
      data?: unknown;
      modality?: string;
      domain?: string;
      sample_count?: number;
      effect_size?: number;
      p_value?: number;
      notes?: string;
    }
  ): Promise<EvaluationRecordResponse> {
    return this.request(`/${this.apiVersion}/patterns/${encodeURIComponent(patternId)}/replications`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  async checkApplicability(
    patternId: string,
    req: { domain?: string; modality?: string; features?: string[]; observation?: Record<string, unknown>; sample_count?: number }
  ): Promise<ApplicabilityCheckResponse> {
    return this.request(`/${this.apiVersion}/patterns/${encodeURIComponent(patternId)}/applicability`, {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async search(query: string | Record<string, unknown>, matching = "hybrid", domain = "general", topK = 10): Promise<SearchMatch[]> {
    return this.request("/search", {
      method: "POST",
      body: JSON.stringify({ query, matching, domain, top_k: topK }),
    });
  }

  async scanOccurrences(patternId: string, data: unknown, modality = "tabular", domain = "general"): Promise<OccurrenceScanResponse> {
    return this.request("/occurrences/scan", {
      method: "POST",
      body: JSON.stringify({ pattern_id: patternId, data, modality, domain }),
    });
  }

  async analyzeContradiction(patternAId: string, patternBId: string): Promise<ContradictionAnalysisResponse> {
    return this.request("/contradictions", {
      method: "POST",
      body: JSON.stringify({ pattern_a_id: patternAId, pattern_b_id: patternBId }),
    });
  }

  async composePatterns(
    patternIds: string[],
    options?: { grammar?: string; name?: string; order_support_ratio?: number }
  ): Promise<CompositionResponse> {
    return this.request("/compose", {
      method: "POST",
      body: JSON.stringify({ pattern_ids: patternIds, ...options }),
    });
  }

  async listPacks(): Promise<Record<string, unknown>[]> {
    return this.request("/packs");
  }

  async getPack(packId: string, version = "latest"): Promise<Record<string, unknown>> {
    return this.request(`/packs/${encodeURIComponent(packId)}/${encodeURIComponent(version)}`);
  }

  async installPack(packPayload: Record<string, unknown>): Promise<{ pack_id: string; version: string; installed_patterns: number }> {
    return this.request("/packs", {
      method: "POST",
      body: JSON.stringify(packPayload),
    });
  }
}

/** @deprecated Renamed to VeriPatternError / VeriPatternRecord / VeriPatternClient */
export { VeriPatternError as UPIError, VeriPatternClient as UPIClient };
export type { VeriPatternRecord as UPIPattern };
