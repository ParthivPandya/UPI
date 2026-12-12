/**
 * Minimal typed TypeScript SDK client for the Universal Pattern Intelligence (UPI) REST API.
 */
export interface UPIPattern {
  pattern_id: string;
  name: string;
  pattern_family: string;
  pattern_type: string;
  version: string;
  context: { domain: string; modality: string };
  lifecycle: { verification_state: string; discovery_state: string };
}

export class UPIClient {
  constructor(private readonly baseUrl: string, private readonly apiKey?: string) {}

  private headers(): Record<string, string> {
    const h: Record<string, string> = { "Content-Type": "application/json" };
    if (this.apiKey) h["X-API-Key"] = this.apiKey;
    return h;
  }

  async health(): Promise<{ status: string; version: string }> {
    const res = await fetch(`${this.baseUrl}/health`);
    return res.json();
  }

  async listPatterns(): Promise<UPIPattern[]> {
    const res = await fetch(`${this.baseUrl}/patterns`, { headers: this.headers() });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async discover(data: unknown, modality = "tabular", domain = "general") {
    const res = await fetch(`${this.baseUrl}/discover`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify({ data, modality, domain }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }

  async search(query: string | Record<string, unknown>, matching = "hybrid") {
    const res = await fetch(`${this.baseUrl}/search`, {
      method: "POST",
      headers: this.headers(),
      body: JSON.stringify({ query, matching }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  }
}
