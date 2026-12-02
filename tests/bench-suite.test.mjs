import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');

import {
  BENCH_WORKLOADS,
  WORKLOAD_IDS,
  buildScaledEmbeddingBuffers,
  buildWasmDotModule,
  classifyNielsenThreshold,
  dotI32Js,
  getEmbeddingBuffers,
  getPublicWorkloads,
  getTriageDocuments,
  getWorkloadById,
  instantiateWasmDotRunner,
  runJsCpuWorkload,
  scoreEmbeddingFromArrays,
  serializeWorkloadPayload,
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

  const gpuScored = scoreEmbeddingFromArrays(12, qNorm, dots, cNorms, 0.85, 14.2);
  const jsScored = runJsCpuWorkload('embedding-cosine-4k', 12);

  assert.equal(gpuScored.backend, 'webgpu-compute');
  assert.equal(gpuScored.coldSetupMs, 14.2);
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

  assert.equal(profile.schemaVersion, '1.1.0');
  assert.ok(!Number.isNaN(Date.parse(profile.generatedAt)));
  assert.equal(profile.userAgent, 'Node-Test-Agent/1.0');
  assert.equal(profile.capabilities.totalProbed, 5);
  assert.equal(profile.capabilities.supportedCount, 2);
  assert.equal(profile.consistency.allChecksumsMatch, true);
  assert.equal(profile.consistency.workloadsVerified, 1);
  assert.equal(profile.consistency.mismatches.length, 0);

  assert.equal(profile.summary.fastestLocalBackend, 'wasm-i32');
  assert.equal(profile.summary.fastestLocalDurationMs, 0.45);
  assert.equal(profile.summary.fastestLocalColdTotalMs, 0.45);
  assert.equal(profile.summary.coldSetupErasesLocalWin, false);
  assert.equal(profile.summary.nielsenThresholds.localColdTier, '<=100ms (instant)');
  assert.equal(profile.summary.nielsenThresholds.edgeTier, '<=100ms (instant)');
  assert.equal(profile.summary.edgeRoundTripMs, 42.5);
  assert.equal(profile.summary.edgeComputeMs, 0.6);
  assert.equal(profile.summary.networkOverheadMs, 41.9);
  assert.equal(profile.summary.wasmSpeedupVsJs, 4);
  assert.ok(profile.summary.localVsEdgeSpeedup > 90);
  assert.match(profile.summary.verdict, /Local wasm-i32 completed in 0\.45 ms/);

  // Verify single-backend workload does not falsely claim cross-backend parity verification
  const singleBackendProfile = summarizeBenchProfile({
    results: [jsRun]
  });
  assert.equal(singleBackendProfile.consistency.workloadsVerified, 0);

  // Verify checksum mismatch detection
  const mismatchedProfile = summarizeBenchProfile({
    results: [jsRun, { ...wasmLike, checksum: '0xdeadbeef' }]
  });
  assert.equal(mismatchedProfile.consistency.allChecksumsMatch, false);
  assert.equal(mismatchedProfile.consistency.mismatches.length, 1);
  assert.equal(mismatchedProfile.consistency.mismatches[0].backend, 'wasm-i32');

  // Verify cold-setup falsification signal when warm local < Edge RTT but coldSetup + warm > Edge RTT
  const coldErasedProfile = summarizeBenchProfile({
    results: [
      { ...jsRun, backend: 'webgpu-compute', durationMs: 2.0, coldSetupMs: 120.0 },
      { ...edgeLike, durationMs: 35.0, edgeComputeMs: 0.5 }
    ]
  });
  assert.equal(coldErasedProfile.summary.coldSetupErasesLocalWin, true);
  assert.equal(coldErasedProfile.summary.fastestLocalColdTotalMs, 122.0);
  assert.equal(coldErasedProfile.summary.nielsenThresholds.localColdTier, '<=1000ms (flow)');
  assert.match(coldErasedProfile.summary.verdict, /Falsification signal: cold setup/);

  // Verify falsification verdict when local warm execution is slower than Edge RTT
  const edgeFasterProfile = summarizeBenchProfile({
    results: [
      { ...jsRun, backend: 'wasm-i32', durationMs: 85.0, coldSetupMs: 12.5 },
      { ...edgeLike, durationMs: 25.0, edgeComputeMs: 0.5 }
    ]
  });
  assert.match(edgeFasterProfile.summary.verdict, /Edge was 3\.4x faster/);
  assert.equal(edgeFasterProfile.summary.fastestLocalColdTotalMs, 97.5);
});

test('buildScaledEmbeddingBuffers, serializeWorkloadPayload, and classifyNielsenThreshold behave deterministically', () => {
  for (const n of [16, 256, 2048, 8192]) {
    const buf = buildScaledEmbeddingBuffers(n, 256);
    assert.equal(buf.candidateCount, n);
    assert.equal(buf.dims, 256);
    assert.equal(buf.candidateMatrix.length, n * 256);
    assert.ok(buf.payloadBytes > n * 256 * 4);
  }

  for (const id of WORKLOAD_IDS) {
    const payload = serializeWorkloadPayload(id);
    assert.equal(payload.kind, id);
    const bytes = new TextEncoder().encode(JSON.stringify(payload)).byteLength;
    assert.ok(bytes > 1000, `${id} serialized payload should exceed 1 KB (got ${bytes})`);
  }

  assert.equal(classifyNielsenThreshold(12), '<=100ms (instant)');
  assert.equal(classifyNielsenThreshold(450), '<=1000ms (flow)');
  assert.equal(classifyNielsenThreshold(1250), '>1000ms (attention break)');
  assert.equal(classifyNielsenThreshold(null), 'unmeasured');
});

test('Worker routes serve workloads, deterministic edge baseline, no-cache static assets, and strict CSP headers', async () => {
  const mockEnv = {
    ASSETS: {
      async fetch(request) {
        const url = new URL(request.url);
        const rel = url.pathname === '/' ? 'index.html' : url.pathname.replace(/^\/+/, '');
        const full = path.join(root, 'public', rel);
        if (!fs.existsSync(full)) {
          return new Response('Not found', { status: 404 });
        }
        const contentType = rel.endsWith('.html')
          ? 'text/html'
          : rel.endsWith('.css')
            ? 'text/css; charset=utf-8'
            : 'application/javascript; charset=utf-8';
        return new Response(fs.readFileSync(full), {
          status: 200,
          headers: {
            'Content-Type': contentType,
            'X-Frame-Options': 'DENY'
          }
        });
      }
    }
  };

  // GET / and static assets must set Cache-Control: no-cache, strip X-Frame-Options, and allow aifoc.us iframe embedding
  for (const assetPath of [
    '/',
    '/index.html',
    '/styles.css',
    '/app.js',
    '/lib/bench-suite.js',
    '/lib/syntax-highlight.js'
  ]) {
    const res = await worker.fetch(new Request(`https://example.test${assetPath}`), mockEnv);
    assert.equal(res.status, 200, `${assetPath} should return 200`);
    assert.equal(res.headers.get('cache-control'), 'no-cache', `${assetPath} must set Cache-Control: no-cache`);
    assert.equal(res.headers.get('x-frame-options'), null, `${assetPath} must not set X-Frame-Options`);
    const csp = res.headers.get('content-security-policy') || '';
    assert.match(csp, /'wasm-unsafe-eval'/);
    assert.match(csp, /frame-ancestors 'self' https:\/\/aifoc\.us https:\/\/\*\.aifoc\.us http:\/\/localhost:\* http:\/\/127\.0\.0\.1:\*/);
  }

  // Verify wrangler.jsonc run_worker_first covers HTML, CSS, JS, lib, and API
  const wrangler = JSON.parse(fs.readFileSync(path.join(root, 'wrangler.jsonc'), 'utf8'));
  const routes = wrangler.assets?.run_worker_first || [];
  for (const required of ['/', '/index.html', '/styles.css', '/app.js', '/lib/*', '/api/*']) {
    assert.ok(routes.includes(required), `wrangler.jsonc run_worker_first must include ${required}`);
  }

  // Verify GET / enforces charset=utf-8 on HTML
  const rootRes = await worker.fetch(new Request('https://example.test/'), mockEnv);
  assert.equal(rootRes.headers.get('content-type'), 'text/html; charset=utf-8');

  // Verify public/index.html top-to-bottom flow, zero inline script / on*= handlers,
  // responsive @container diagram (zero <svg><text>), and target="_blank" rel="noopener noreferrer" on external links
  const indexHtml = fs.readFileSync(path.join(root, 'public/index.html'), 'utf8');
  assert.equal(/<script(?![^>]*\bsrc=)[^>]*>/i.test(indexHtml), false, 'Inline <script> is forbidden');
  assert.equal(/\son[a-z]+\s*=/i.test(indexHtml), false, 'Inline on*= attribute is forbidden');
  assert.equal(/<svg[\s\S]*?<text\b/i.test(indexHtml), false, 'Static <svg><text> diagrams are forbidden');
  assert.ok(indexHtml.includes('class="diagram-card"'), 'Responsive HTML/CSS diagram card must be present');

  const extLinks = indexHtml.match(/<a\b[^>]*href="https?:\/\/[^"]+"[^>]*>/gi) || [];
  assert.ok(extLinks.length >= 7);
  for (const tag of extLinks) {
    assert.ok(/target="_blank"/i.test(tag), `External link missing target="_blank": ${tag}`);
    assert.ok(/rel="[^"]*noopener[^"]*noreferrer[^"]*"/i.test(tag), `External link missing rel="noopener noreferrer": ${tag}`);
  }

  const demoIdx = indexHtml.indexOf('id="live-demo"');
  const devIdx = indexHtml.indexOf('id="developer-code"');
  assert.ok(demoIdx > 0 && devIdx > 0 && demoIdx < devIdx, 'Live demo must precede #developer-code');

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

  // POST /api/edge-baseline with real full-payload upload
  const fullPayload = serializeWorkloadPayload('embedding-cosine-4k');
  const fullUploadRes = await worker.fetch(
    new Request('https://example.test/api/edge-baseline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workloadId: 'embedding-cosine-4k', iterations: 10, payload: fullPayload })
    }),
    mockEnv
  );
  assert.equal(fullUploadRes.status, 200);
  const fullUploadJson = await fullUploadRes.json();
  assert.equal(fullUploadJson.uploadMode, 'full-payload');
  assert.ok(fullUploadJson.requestPayloadBytes > 10000);
  assert.equal(fullUploadRes.headers.get('x-edge-upload-mode'), 'full-payload');

  // Error statuses: malformed JSON (400), non-positive/NaN iterations (400), unknown API route (404), bad workload (400), wrong method (405)
  const badJsonRes = await worker.fetch(
    new Request('https://example.test/api/edge-baseline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{invalid-json'
    }),
    mockEnv
  );
  assert.equal(badJsonRes.status, 400);

  const badIterRes = await worker.fetch(
    new Request('https://example.test/api/edge-baseline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workloadId: 'doc-triage-2k', iterations: 0 })
    }),
    mockEnv
  );
  assert.equal(badIterRes.status, 400);

  const nanIterRes = await worker.fetch(
    new Request('https://example.test/api/edge-baseline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workloadId: 'doc-triage-2k', iterations: 'not-a-number' })
    }),
    mockEnv
  );
  assert.equal(nanIterRes.status, 400);

  const unknownApiRes = await worker.fetch(new Request('https://example.test/api/unknown'), mockEnv);
  assert.equal(unknownApiRes.status, 404);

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
