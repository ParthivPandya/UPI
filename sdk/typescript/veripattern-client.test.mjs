import test from "node:test";
import assert from "node:assert/strict";
import { VeriPatternClient, VeriPatternError } from "./veripattern-client.ts";

test("VeriPatternClient handles pagination, /v1 replication endpoints, scan/contradiction/compose parity, retries, and typed errors", async () => {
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
      return new Response(JSON.stringify({ replication_status: "INDEPENDENCE_VERIFIED", is_eligible: true }), { status: 201 });
    }
    if (String(url).includes("/occurrences/scan")) {
      return new Response(JSON.stringify({ pattern_id: "P-1", found_count: 3, occurrences: [] }), { status: 200 });
    }
    if (String(url).includes("/contradictions")) {
      return new Response(JSON.stringify({ pattern_a_id: "P-1", pattern_b_id: "P-2", is_contradiction: true }), { status: 200 });
    }
    if (String(url).includes("/compose")) {
      return new Response(JSON.stringify({ grammar: "P-1 -> P-2", order_supported: true, warnings: [] }), { status: 200 });
    }
    if (String(url).includes("/missing")) {
      return new Response(JSON.stringify({ detail: "Pattern not found." }), { status: 404 });
    }
    return new Response(JSON.stringify([]), { status: 200 });
  };

  try {
    const client = new VeriPatternClient("http://localhost:8000/", { apiKey: "secret-k", retries: 2, timeoutMs: 3000 });
    const list = await client.listPatterns({ domain: "wind", limit: 10, offset: 20 });
    assert.deepEqual(list, []);
    assert.equal(retryCount, 1);
    assert.ok(calls.some((c) => c.url.endsWith("/patterns?domain=wind&limit=10&offset=20")));

    const sc = await client.getScorecard("P-1");
    assert.equal(sc.verification_state, "verified");

    const rep = await client.submitReplication("P-1", {
      replication: {
        dataset_id: "ds-b",
        source_id: "plant-b",
        cohort_id: "c-2",
        independence_method: "verified_cohort",
        is_independent_replication: true,
      },
      sample_count: 80,
      p_value: 0.002,
    });
    assert.equal(rep.replication_status, "INDEPENDENCE_VERIFIED");

    const scan = await client.scanOccurrences("P-1", [1, 2, 3]);
    assert.equal(scan.found_count, 3);

    const contra = await client.analyzeContradiction("P-1", "P-2");
    assert.equal(contra.is_contradiction, true);

    const comp = await client.composePatterns(["P-1", "P-2"], { grammar: "P-1 -> P-2" });
    assert.equal(comp.order_supported, true);

    await assert.rejects(
      () => client.getPattern("missing"),
      (err) => err instanceof VeriPatternError && err.status === 404 && err.detail === "Pattern not found."
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});
