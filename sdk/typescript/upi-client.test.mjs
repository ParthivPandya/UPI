import test from "node:test";
import assert from "node:assert/strict";
import { UPIClient, UPIError } from "./upi-client.ts";

test("UPIClient handles pagination, /v1 replication endpoints, retries, and typed errors", async () => {
  const calls = [];
  let retryCount = 0;
  const origFetch = globalThis.fetch;

  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), method: init?.method ?? "GET", headers: init?.headers });
    if (String(url).includes("/patterns?") && retryCount === 0) {
      retryCount++;
      return new Response(JSON.stringify({ detail: "Temporary busy" }), { status: 503 });
    }
    if (String(url).includes("/scorecard")) {
      return new Response(JSON.stringify({ pattern_id: "P-1", verification_state: "verified" }), { status: 200 });
    }
    if (String(url).includes("/replications")) {
      return new Response(JSON.stringify({ replication_status: "verified_independent", is_eligible: true }), { status: 201 });
    }
    if (String(url).includes("/missing")) {
      return new Response(JSON.stringify({ detail: "Pattern not found." }), { status: 404 });
    }
    return new Response(JSON.stringify([]), { status: 200 });
  };

  try {
    const client = new UPIClient("http://localhost:8000/", { apiKey: "secret-k", retries: 2, timeoutMs: 3000 });
    const list = await client.listPatterns({ domain: "wind", limit: 10, offset: 20 });
    assert.deepEqual(list, []);
    assert.equal(retryCount, 1);
    assert.ok(calls.some((c) => c.url.endsWith("/patterns?domain=wind&limit=10&offset=20")));

    const sc = await client.getScorecard("P-1");
    assert.equal(sc.verification_state, "verified");
    assert.ok(calls.some((c) => c.url.endsWith("/v1/patterns/P-1/scorecard")));

    const rep = await client.submitReplication("P-1", {
      replication: {
        dataset_id: "ds-b",
        source_id: "plant-b",
        independence_method: "verified_cohort",
        is_independent_replication: true,
      },
      sample_count: 80,
      p_value: 0.002,
    });
    assert.equal(rep.replication_status, "verified_independent");

    await assert.rejects(
      () => client.getPattern("missing"),
      (err) => err instanceof UPIError && err.status === 404 && err.detail === "Pattern not found."
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});
