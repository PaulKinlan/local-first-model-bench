import test from 'node:test';
import assert from 'node:assert/strict';

import {
  BENCH_WORKLOADS,
  WORKLOAD_IDS,
  buildWasmDotModule,
  dotI32Js,
  getEmbeddingBuffers,
  getPublicWorkloads,
  getTriageDocuments,
  getWorkloadById,
  instantiateWasmDotRunner,
  runJsCpuWorkload,
  scoreEmbeddingFromArrays,
  summarizeBenchProfile
} from '../public/lib/bench-suite.js';
import worker from '../src/worker.ts';

test('buildWasmDotModule produces valid WebAssembly binary with matching dot_i32 output', async () => {
  const bytes = buildWasmDotModule();
  assert.ok(bytes instanceof Uint8Array, 'buildWasmDotModule should return Uint8Array');
  assert.deepEqual(Array.from(bytes.slice(0, 8)), [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
  assert.equal(WebAssembly.validate(bytes), true, 'Wasm module bytes must pass WebAssembly.validate');

  const runner = await instantiateWasmDotRunner();
  assert.ok(runner.memory instanceof WebAssembly.Memory);
  assert.equal(typeof runner.dot_i32, 'function');

  // Verify len <= 0 returns 0
  assert.equal(runner.dot_i32(0, 0, 0), 0);
  assert.equal(runner.dot_i32(0, 0, -5), 0);

  // Verify positive + negative fixed-point dot products match JS reference
  const view = new Int32Array(runner.memory.buffer);
  const vecA = new Int32Array([120, -45, 300, -19, 0, 88, -210, 17]);
  const vecB = new Int32Array([-3, 14, 22, -11, 999, 5, -7, 42]);
  view.set(vecA, 16384); // byte offset 65536
  view.set(vecB, 16640); // byte offset 66560

  const wasmDot = runner.dot_i32(16384 * 4, 16640 * 4, vecA.length);
  const jsDot = dotI32Js(vecA, 0, vecB, 0, vecA.length);
  assert.equal(wasmDot, jsDot);
});

test('BENCH_WORKLOADS exposes expected deterministic workload IDs and public descriptors', () => {
  assert.deepEqual(WORKLOAD_IDS, ['doc-triage-2k', 'embedding-cosine-4k', 'json-extract-batch']);
  assert.throws(() => getWorkloadById('nonexistent-workload'), /Unknown workloadId/);

  const publicList = getPublicWorkloads();
  assert.equal(publicList.length, 3);
  for (const descriptor of publicList) {
    assert.ok(descriptor.payloadBytes > 0);
    assert.ok(descriptor.defaultIterations >= 1);
    assert.ok(descriptor.vectorDims >= 16);
    assert.ok(BENCH_WORKLOADS[descriptor.id]);
  }

  const docs = getTriageDocuments();
  assert.equal(docs.length, 16);
  const corpusBytes = docs.reduce((sum, d) => sum + d.text.length, 0);
  assert.ok(corpusBytes > 1800 && corpusBytes < 2600, `Unexpected triage corpus byte size: ${corpusBytes}`);
});

test('JS CPU and compiled Wasm linear memory produce identical deterministic checksums and summaries', async () => {
  const runner = await instantiateWasmDotRunner();

  for (const workloadId of WORKLOAD_IDS) {
    const jsRunA = runJsCpuWorkload(workloadId, 15);
    const jsRunB = runJsCpuWorkload(workloadId, 15);
    const wasmRun = runner.runWorkload(workloadId, 15);

    assert.equal(jsRunA.checksum, jsRunB.checksum, `${workloadId}: repeated JS runs must be deterministic`);
    assert.equal(wasmRun.checksum, jsRunA.checksum, `${workloadId}: Wasm checksum must match JS CPU`);
    assert.deepEqual(wasmRun.resultSummary, jsRunA.resultSummary, `${workloadId}: Wasm summary must match JS CPU`);
    assert.equal(wasmRun.iterations, 15);
    assert.ok(jsRunA.durationMs > 0);
    assert.ok(wasmRun.durationMs > 0);
    assert.ok(wasmRun.opsPerSecond > 0);
  }

  const embeddingResult = runJsCpuWorkload('embedding-cosine-4k', 10);
  assert.equal(embeddingResult.resultSummary.topLabel, 'cand-11-local-wasm-hybrid');
});

test('scoreEmbeddingFromArrays matches runJsCpuWorkload checksum bit-for-bit', () => {
  const { dims, candidateCount, queryVec, candidateMatrix } = getEmbeddingBuffers();
  const qNorm = dotI32Js(queryVec, 0, queryVec, 0, dims);
  const dots = new Int32Array(candidateCount);
  const cNorms = new Int32Array(candidateCount);
  for (let c = 0; c < candidateCount; c++) {
    dots[c] = dotI32Js(queryVec, 0, candidateMatrix, c * dims, dims);
    cNorms[c] = dotI32Js(candidateMatrix, c * dims, candidateMatrix, c * dims, dims);
  }

  const gpuScored = scoreEmbeddingFromArrays(12, qNorm, dots, cNorms, 0.85);
  const jsScored = runJsCpuWorkload('embedding-cosine-4k', 12);

  assert.equal(gpuScored.backend, 'webgpu-compute');
  assert.equal(gpuScored.checksum, jsScored.checksum);
  assert.deepEqual(gpuScored.resultSummary, jsScored.resultSummary);
});

test('summarizeBenchProfile enforces schema invariants, consistency checks, and latency calculations', () => {
  const jsRun = runJsCpuWorkload('embedding-cosine-4k', 20);
  const wasmLike = { ...jsRun, backend: 'wasm-i32', durationMs: 0.45 };
  const edgeLike = {
    ...jsRun,
    backend: 'edge-worker-rtt',
    durationMs: 42.5,
    edgeComputeMs: 0.6,
    payloadBytes: 1240,
    colo: 'LHR'
  };

  const profile = summarizeBenchProfile({
    userAgent: 'Node-Test-Agent/1.0',
    capabilities: {
      webgpu: { supported: true, status: 'Supported + Benchmarked', detail: 'Mock GPU' },
      webnn: { supported: false, status: 'Not exposed in this browser', detail: '' },
      promptApi: { supported: false },
      summarizerApi: { supported: false },
      wasm: { supported: true, status: 'Supported + Benchmarked', detail: '141 bytes' }
    },
    results: [{ ...jsRun, durationMs: 1.8 }, wasmLike, edgeLike]
  });

  assert.equal(profile.schemaVersion, '1.0.0');
  assert.ok(!Number.isNaN(Date.parse(profile.generatedAt)));
  assert.equal(profile.userAgent, 'Node-Test-Agent/1.0');
  assert.equal(profile.capabilities.totalProbed, 5);
  assert.equal(profile.capabilities.supportedCount, 2);
  assert.equal(profile.consistency.allChecksumsMatch, true);
  assert.equal(profile.consistency.workloadsVerified, 1);
  assert.equal(profile.consistency.mismatches.length, 0);

  assert.equal(profile.summary.fastestLocalBackend, 'wasm-i32');
  assert.equal(profile.summary.fastestLocalDurationMs, 0.45);
  assert.equal(profile.summary.edgeRoundTripMs, 42.5);
  assert.equal(profile.summary.edgeComputeMs, 0.6);
  assert.equal(profile.summary.networkOverheadMs, 41.9);
  assert.equal(profile.summary.wasmSpeedupVsJs, 4);
  assert.ok(profile.summary.localVsEdgeSpeedup > 90);
  assert.match(profile.summary.verdict, /Local wasm-i32 completed in 0\.45 ms/);

  // Verify checksum mismatch detection
  const mismatchedProfile = summarizeBenchProfile({
    results: [jsRun, { ...wasmLike, checksum: '0xdeadbeef' }]
  });
  assert.equal(mismatchedProfile.consistency.allChecksumsMatch, false);
  assert.equal(mismatchedProfile.consistency.mismatches.length, 1);
  assert.equal(mismatchedProfile.consistency.mismatches[0].backend, 'wasm-i32');
});

test('Worker routes serve workloads, deterministic edge baseline, and strict CSP headers', async () => {
  const mockEnv = {
    ASSETS: {
      async fetch() {
        return new Response('<!DOCTYPE html><title>Bench</title>', {
          status: 200,
          headers: { 'Content-Type': 'text/html; charset=utf-8' }
        });
      }
    }
  };

  // GET /
  const homeRes = await worker.fetch(new Request('https://example.test/'), mockEnv);
  assert.equal(homeRes.status, 200);
  const csp = homeRes.headers.get('content-security-policy') || '';
  assert.match(csp, /'wasm-unsafe-eval'/);
  assert.match(csp, /frame-ancestors 'self' https:\/\/aifoc\.us https:\/\/\*\.aifoc\.us/);

  // GET /api/workloads
  const workloadsRes = await worker.fetch(new Request('https://example.test/api/workloads'), mockEnv);
  assert.equal(workloadsRes.status, 200);
  const workloadsJson = await workloadsRes.json();
  assert.equal(workloadsJson.workloads.length, 3);
  assert.equal(workloadsJson.wasmModuleBytes, buildWasmDotModule().byteLength);

  // POST /api/edge-baseline
  const edgeRes = await worker.fetch(
    new Request('https://example.test/api/edge-baseline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workloadId: 'doc-triage-2k', iterations: 15 })
    }),
    mockEnv
  );
  assert.equal(edgeRes.status, 200);
  const rawBody = await edgeRes.text();
  const edgeJson = JSON.parse(rawBody);
  const localRef = runJsCpuWorkload('doc-triage-2k', 15);
  assert.equal(edgeJson.checksum, localRef.checksum);
  assert.deepEqual(edgeJson.resultSummary, localRef.resultSummary);
  assert.equal(edgeJson.responsePayloadBytes, new TextEncoder().encode(rawBody).byteLength);
  assert.ok(edgeJson.edgeComputeMs > 0);

  // Error statuses
  const badWorkloadRes = await worker.fetch(
    new Request('https://example.test/api/edge-baseline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workloadId: 'invalid-id' })
    }),
    mockEnv
  );
  assert.equal(badWorkloadRes.status, 400);

  const wrongMethodRes = await worker.fetch(
    new Request('https://example.test/api/workloads', { method: 'POST' }),
    mockEnv
  );
  assert.equal(wrongMethodRes.status, 405);
});
