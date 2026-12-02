/**
 * Pure isomorphic benchmark suite, deterministic workload corpus, compact Wasm
 * fixed-point dot-product module generator, and telemetry profile summarizer.
 *
 * Runs unmodified in browsers, Node test runners, and Cloudflare Workers.
 */

const FNV_OFFSET_BASIS = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

/**
 * Deterministic 32-bit PRNG (Mulberry32) for reproducible synthetic vectors.
 * @param {number} seed
 * @returns {() => number}
 */
function createPrng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Compute deterministic 32-bit FNV-1a hash over a string.
 * @param {string} input
 * @returns {number} unsigned 32-bit integer
 */
export function fnv1a32(input) {
  let hash = FNV_OFFSET_BASIS;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i) & 0xff;
    hash = Math.imul(hash, FNV_PRIME) >>> 0;
  }
  return hash >>> 0;
}

/**
 * Fold an integer value into an existing FNV-1a accumulator.
 * @param {number} hash
 * @param {number} value
 * @returns {number}
 */
function fnvMixInt32(hash, value) {
  let h = hash >>> 0;
  const v = value | 0;
  h ^= v & 0xff;
  h = Math.imul(h, FNV_PRIME) >>> 0;
  h ^= (v >>> 8) & 0xff;
  h = Math.imul(h, FNV_PRIME) >>> 0;
  h ^= (v >>> 16) & 0xff;
  h = Math.imul(h, FNV_PRIME) >>> 0;
  h ^= (v >>> 24) & 0xff;
  h = Math.imul(h, FNV_PRIME) >>> 0;
  return h >>> 0;
}

/**
 * Format unsigned 32-bit integer as fixed-width hex string.
 * @param {number} hash
 * @returns {string}
 */
function formatChecksum(hash) {
  return `0x${(hash >>> 0).toString(16).padStart(8, '0')}`;
}

/**
 * Unsigned LEB128 encoder for WebAssembly binary sections.
 * @param {number} value
 * @returns {number[]}
 */
function encodeUleb128(value) {
  const bytes = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) byte |= 0x80;
    bytes.push(byte);
  } while (v !== 0);
  return bytes;
}

/**
 * Encode an ASCII string as a length-prefixed WebAssembly name.
 * @param {string} str
 * @returns {number[]}
 */
function encodeWasmName(str) {
  const encoded = [];
  for (let i = 0; i < str.length; i++) {
    encoded.push(str.charCodeAt(i) & 0x7f);
  }
  return [...encodeUleb128(encoded.length), ...encoded];
}

/**
 * Wrap payload bytes inside a numbered WebAssembly section.
 * @param {number} sectionId
 * @param {number[]} payload
 * @returns {number[]}
 */
function encodeWasmSection(sectionId, payload) {
  return [sectionId, ...encodeUleb128(payload.length), ...payload];
}

/**
 * Generate a compact valid WebAssembly binary module exporting:
 * - `memory`: 4 pages (256 KiB) of linear memory
 * - `dot_i32(ptrA: i32, ptrB: i32, len: i32) -> i32`: wrapping 32-bit inner product
 *
 * @returns {Uint8Array}
 */
export function buildWasmDotModule() {
  // Magic "\0asm" + version 1
  const header = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

  // Type section (1): 1 func type (i32, i32, i32) -> (i32)
  const typeSection = encodeWasmSection(1, [
    0x01, // count
    0x60, // func
    0x03, 0x7f, 0x7f, 0x7f, // params: i32, i32, i32
    0x01, 0x7f // results: i32
  ]);

  // Function section (3): 1 function of type 0
  const functionSection = encodeWasmSection(3, [
    0x01, // count
    0x00 // type index 0
  ]);

  // Memory section (5): 1 linear memory, min 4 pages (256 KiB), unbounded max
  const memorySection = encodeWasmSection(5, [
    0x01, // count
    0x00, // flags: min only
    0x04 // initial 4 pages
  ]);

  // Export section (7): export "memory" (mem 0) and "dot_i32" (func 0)
  const exportSection = encodeWasmSection(7, [
    0x02, // count
    ...encodeWasmName('memory'), 0x02, 0x00,
    ...encodeWasmName('dot_i32'), 0x00, 0x00
  ]);

  // Function body for dot_i32(local 0 = ptrA, local 1 = ptrB, local 2 = len)
  // Extra locals: local 3 = idx (i32), local 4 = acc (i32)
  const fnInstructions = [
    // if (len <= 0) return 0
    0x20, 0x02, // local.get 2 (len)
    0x41, 0x00, // i32.const 0
    0x4c, // i32.le_s
    0x04, 0x40, // if (void)
    0x41, 0x00, // i32.const 0
    0x0f, // return
    0x0b, // end if

    // loop over idx = 0 .. len - 1
    0x03, 0x40, // loop (void)
    0x20, 0x00, // local.get 0 (ptrA)
    0x20, 0x03, // local.get 3 (idx)
    0x41, 0x02, // i32.const 2
    0x74, // i32.shl (idx * 4)
    0x6a, // i32.add
    0x28, 0x02, 0x00, // i32.load align=2 offset=0

    0x20, 0x01, // local.get 1 (ptrB)
    0x20, 0x03, // local.get 3 (idx)
    0x41, 0x02, // i32.const 2
    0x74, // i32.shl (idx * 4)
    0x6a, // i32.add
    0x28, 0x02, 0x00, // i32.load align=2 offset=0

    0x6c, // i32.mul
    0x20, 0x04, // local.get 4 (acc)
    0x6a, // i32.add
    0x21, 0x04, // local.set 4

    0x20, 0x03, // local.get 3 (idx)
    0x41, 0x01, // i32.const 1
    0x6a, // i32.add
    0x22, 0x03, // local.tee 3

    0x20, 0x02, // local.get 2 (len)
    0x48, // i32.lt_s
    0x0d, 0x00, // br_if 0
    0x0b, // end loop

    0x20, 0x04, // local.get 4 (acc)
    0x0b // end function
  ];

  const fnBody = [
    0x01, // 1 local declaration group
    0x02, 0x7f, // 2 x i32 locals (idx, acc)
    ...fnInstructions
  ];

  const codeSection = encodeWasmSection(10, [
    0x01, // 1 function body
    ...encodeUleb128(fnBody.length),
    ...fnBody
  ]);

  return new Uint8Array([
    ...header,
    ...typeSection,
    ...functionSection,
    ...memorySection,
    ...exportSection,
    ...codeSection
  ]);
}

/**
 * Pure JS reference 32-bit wrapping dot product matching Wasm `dot_i32`.
 * @param {Int32Array} arrA
 * @param {number} offsetA
 * @param {Int32Array} arrB
 * @param {number} offsetB
 * @param {number} len
 * @returns {number} signed 32-bit integer
 */
export function dotI32Js(arrA, offsetA, arrB, offsetB, len) {
  if (len <= 0) return 0;
  let acc = 0;
  for (let i = 0; i < len; i++) {
    acc = (acc + Math.imul(arrA[offsetA + i], arrB[offsetB + i])) | 0;
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Deterministic Workload Corpus Construction
// ---------------------------------------------------------------------------

const TRIAGE_DOCUMENTS = [
  { id: 'doc-01', text: 'WebGPU adapter failed shader validation during float16 subgroup probe on integrated GPU driver; fallback to int32 Wasm dot kernel active.' },
  { id: 'doc-02', text: 'Cloudflare Worker edge round-trip measured 44 ms over TLS 1.3 cold socket compared to 0.9 ms local Wasm linear memory scoring.' },
  { id: 'doc-03', text: 'Chrome Summarizer API availability returned downloadable status; model weights require 1.8 GB local cache allocation before first inference.' },
  { id: 'doc-04', text: 'IndexedDB shard retrieval for 4096-dim embedding matrix completed in 3.2 ms with zero network payload egress.' },
  { id: 'doc-05', text: 'Cross-origin isolation headers verified; SharedArrayBuffer and WebAssembly SIMD paths permitted under strict CSP frame-ancestors policy.' },
  { id: 'doc-06', text: 'Prompt API session aborted after context window overflow at 6144 tokens; retry chunking documents to 512-token slices.' },
  { id: 'doc-07', text: 'WebNN context creation timed out on virtualized CPU backend; falling back cleanly to deterministic JS typed-array execution.' },
  { id: 'doc-08', text: 'Edge baseline worker processed JSON triage batch in 0.41 ms CPU time while client observed 52.8 ms total HTTP round-trip latency.' },
  { id: 'doc-09', text: 'Quantized int8 weight dequantization reduced memory bandwidth pressure by 3.6x inside the local browser compute pipeline.' },
  { id: 'doc-10', text: 'TLS session resumption trimmed 19 ms off subsequent edge RPC calls, yet local CPU computation remained 28x lower latency.' },
  { id: 'doc-11', text: 'GPU buffer readback via mapAsync introduced 1.4 ms synchronization overhead for batches under 256 vectors.' },
  { id: 'doc-12', text: 'Deterministic FNV-1a checksum verified parity across JavaScript CPU, compiled WebAssembly linear memory, and Edge Worker baselines.' },
  { id: 'doc-13', text: 'Mobile thermal throttling reduced single-thread JS throughput by 18 percent after 120 continuous triage iterations.' },
  { id: 'doc-14', text: 'Zero-copy typed array view over WebAssembly.Memory eliminated per-iteration serialization between JS host and Wasm kernel.' },
  { id: 'doc-15', text: 'Local-first privacy policy blocked transmission of unredacted user text to remote inference endpoints during offline mode.' },
  { id: 'doc-16', text: 'Streaming response headers from edge datacenter LHR confirmed 1280 byte telemetry payload and 0.38 ms server compute time.' }
];

const TRIAGE_KEYWORDS = [
  ['webgpu', 140],
  ['wasm', 130],
  ['webassembly', 130],
  ['latency', 120],
  ['round-trip', 110],
  ['summarizer', 95],
  ['webnn', 90],
  ['prompt', 85],
  ['failed', 160],
  ['aborted', 155],
  ['timeout', 150],
  ['overflow', 145],
  ['fallback', 115],
  ['checksum', 80],
  ['local', 75],
  ['edge', 70],
  ['tls', 65],
  ['offline', 105],
  ['throttling', 125],
  ['memory', 70],
  ['quantized', 85],
  ['validation', 90],
  ['allocation', 60],
  ['telemetry', 55]
];

function buildTriageData() {
  const bins = 64;
  const weightVec = new Int32Array(bins);
  for (const [term, weight] of TRIAGE_KEYWORDS) {
    const bucket = fnv1a32(term) & (bins - 1);
    weightVec[bucket] = (weightVec[bucket] + weight) | 0;
  }

  let corpusBytes = 0;
  const docVectors = TRIAGE_DOCUMENTS.map((doc) => {
    corpusBytes += doc.text.length;
    const vec = new Int32Array(bins);
    const tokens = doc.text.toLowerCase().match(/[a-z0-9-]+/g) || [];
    for (const token of tokens) {
      const bucket = fnv1a32(token) & (bins - 1);
      vec[bucket] = (vec[bucket] + 1) | 0;
    }
    return { id: doc.id, tokenCount: tokens.length, vec };
  });

  return { bins, corpusBytes, weightVec, docVectors, rawDocs: TRIAGE_DOCUMENTS };
}

function buildEmbeddingData() {
  const dims = 256;
  const candidateCount = 16;
  const rand = createPrng(0x4c4f4341);

  const queryVec = new Int32Array(dims);
  for (let d = 0; d < dims; d++) {
    queryVec[d] = Math.round((rand() * 2 - 1) * 400);
  }

  const candidateLabels = [];
  const candidateMatrix = new Int32Array(candidateCount * dims);
  const targetCandidate = 11;

  for (let c = 0; c < candidateCount; c++) {
    const label = c === targetCandidate
      ? 'cand-11-local-wasm-hybrid'
      : `cand-${String(c).padStart(2, '0')}-model-profile`;
    candidateLabels.push(label);

    const base = c * dims;
    for (let d = 0; d < dims; d++) {
      if (c === targetCandidate) {
        // High positive alignment with deterministic perturbation
        const jitter = Math.round((rand() * 2 - 1) * 45);
        candidateMatrix[base + d] = queryVec[d] + jitter;
      } else {
        candidateMatrix[base + d] = Math.round((rand() * 2 - 1) * 400);
      }
    }
  }

  return { dims, candidateCount, queryVec, candidateMatrix, candidateLabels };
}

function buildJsonExtractData() {
  const dims = 16;
  const rand = createPrng(0x4a534f4e);
  const runtimes = ['wasm-i32', 'js-cpu', 'webgpu', 'edge-worker'];
  const rawPayloads = [];

  for (let i = 0; i < 24; i++) {
    const runtime = runtimes[i % runtimes.length];
    const isEdge = runtime === 'edge-worker';
    const record = {
      id: `rec-${String(i + 1).padStart(2, '0')}`,
      runtime,
      coldStart: i % 5 === 0,
      payloadBytes: 512 + Math.round(rand() * 3584),
      rttMs: isEdge ? Math.round((28 + rand() * 42) * 100) / 100 : 0,
      computeMs: Math.round((0.35 + rand() * 5.2) * 100) / 100,
      tokens: 120 + Math.round(rand() * 480),
      flags: i % 3 === 0 ? ['quantized', 'local-cache'] : ['strict-csp']
    };
    rawPayloads.push(JSON.stringify(record));
  }

  const weightVec = new Int32Array([
    18, -45, 2, -12, 15, 6, 30, 14,
    25, -20, 10, 8, -5, 12, 4, 22
  ]);

  const byteSize = rawPayloads.reduce((sum, s) => sum + s.length, 0);
  return { dims, rawPayloads, weightVec, byteSize };
}

const TRIAGE_DATA = buildTriageData();
const EMBEDDING_DATA = buildEmbeddingData();
const JSON_EXTRACT_DATA = buildJsonExtractData();

/**
 * Standardized deterministic benchmark workloads.
 */
export const BENCH_WORKLOADS = Object.freeze({
  'doc-triage-2k': Object.freeze({
    id: 'doc-triage-2k',
    label: 'Document Triage (2 KB corpus)',
    kind: 'extraction-scoring',
    description:
      'Scores pre-tokenized 64-bin integer vectors built from 16 technical telemetry notices (~2 KB) against severity weights via dot_i32.',
    defaultIterations: 40,
    vectorDims: TRIAGE_DATA.bins,
    itemCount: TRIAGE_DATA.docVectors.length,
    payloadBytes: TRIAGE_DATA.corpusBytes,
    data: TRIAGE_DATA
  }),
  'embedding-cosine-4k': Object.freeze({
    id: 'embedding-cosine-4k',
    label: 'Embedding Cosine Matrix (4,096 dims)',
    kind: 'vector-similarity',
    description:
      'Evaluates quantized integer inner products and cosine similarity across 16 x 256-dim candidate vectors (4,096 total dimensions) against a query vector.',
    defaultIterations: 60,
    vectorDims: EMBEDDING_DATA.dims,
    itemCount: EMBEDDING_DATA.candidateCount,
    payloadBytes: EMBEDDING_DATA.candidateMatrix.byteLength + EMBEDDING_DATA.queryVec.byteLength,
    data: EMBEDDING_DATA
  }),
  'json-extract-batch': Object.freeze({
    id: 'json-extract-batch',
    label: 'JSON Schema Extraction Batch (24 records)',
    kind: 'structured-extract',
    description:
      'Parses 24 serialized telemetry JSON payloads, validates schema types, packs 16-dim feature vectors, and scores priority weights via dot_i32.',
    defaultIterations: 30,
    vectorDims: JSON_EXTRACT_DATA.dims,
    itemCount: JSON_EXTRACT_DATA.rawPayloads.length,
    payloadBytes: JSON_EXTRACT_DATA.byteSize,
    data: JSON_EXTRACT_DATA
  })
});

export const WORKLOAD_IDS = Object.freeze(Object.keys(BENCH_WORKLOADS));

/**
 * Retrieve a workload definition by ID or throw a descriptive error.
 * @param {string} workloadId
 */
export function getWorkloadById(workloadId) {
  if (!Object.prototype.hasOwnProperty.call(BENCH_WORKLOADS, workloadId)) {
    throw new Error(`Unknown workloadId "${workloadId}". Expected one of: ${WORKLOAD_IDS.join(', ')}`);
  }
  return BENCH_WORKLOADS[workloadId];
}

/**
 * Return serializable workload descriptors (safe for GET /api/workloads).
 */
export function getPublicWorkloads() {
  return WORKLOAD_IDS.map((id) => {
    const w = BENCH_WORKLOADS[id];
    return {
      id: w.id,
      label: w.label,
      kind: w.kind,
      description: w.description,
      defaultIterations: w.defaultIterations,
      vectorDims: w.vectorDims,
      itemCount: w.itemCount,
      payloadBytes: w.payloadBytes,
      samplePreview:
        id === 'doc-triage-2k'
          ? TRIAGE_DOCUMENTS.slice(0, 2)
          : id === 'json-extract-batch'
            ? JSON_EXTRACT_DATA.rawPayloads.slice(0, 2).map((s) => JSON.parse(s))
            : {
                dims: EMBEDDING_DATA.dims,
                candidateCount: EMBEDDING_DATA.candidateCount,
                queryHead: Array.from(EMBEDDING_DATA.queryVec.slice(0, 8))
              }
    };
  });
}

/**
 * Expose read-only embedding buffers for WebGPU storage buffer uploads.
 */
export function getEmbeddingBuffers() {
  return {
    dims: EMBEDDING_DATA.dims,
    candidateCount: EMBEDDING_DATA.candidateCount,
    queryVec: EMBEDDING_DATA.queryVec,
    candidateMatrix: EMBEDDING_DATA.candidateMatrix
  };
}

/**
 * Build deterministic scaled embedding buffers for N=16..8192 WebGPU vs. Wasm CPU sweeps.
 * @param {number} candidateCount
 * @param {number} [dims]
 */
export function buildScaledEmbeddingBuffers(candidateCount, dims = 256) {
  const safeN = Math.max(16, Math.min(8192, Math.floor(Number(candidateCount) || 16)));
  const safeDims = Math.max(16, Math.min(256, Math.floor(Number(dims) || 256)));
  const rand = createPrng(0x5343414c ^ safeN);
  const queryVec = new Int32Array(safeDims);
  for (let d = 0; d < safeDims; d++) {
    queryVec[d] = Math.round((rand() * 2 - 1) * 400);
  }
  const candidateMatrix = new Int32Array(safeN * safeDims);
  for (let i = 0; i < candidateMatrix.length; i++) {
    candidateMatrix[i] = Math.round((rand() * 2 - 1) * 400);
  }
  return {
    dims: safeDims,
    candidateCount: safeN,
    queryVec,
    candidateMatrix,
    payloadBytes: queryVec.byteLength + candidateMatrix.byteLength
  };
}

/**
 * Build the real serializable workload corpus payload for full-payload HTTP edge upload mode.
 * @param {string} workloadId
 */
export function serializeWorkloadPayload(workloadId) {
  getWorkloadById(workloadId);
  if (workloadId === 'doc-triage-2k') {
    return {
      kind: 'doc-triage-2k',
      documents: TRIAGE_DOCUMENTS.map((d) => ({ id: d.id, text: d.text }))
    };
  }
  if (workloadId === 'json-extract-batch') {
    return {
      kind: 'json-extract-batch',
      records: JSON_EXTRACT_DATA.rawPayloads.slice()
    };
  }
  return {
    kind: 'embedding-cosine-4k',
    dims: EMBEDDING_DATA.dims,
    candidateCount: EMBEDDING_DATA.candidateCount,
    queryVec: Array.from(EMBEDDING_DATA.queryVec),
    candidateMatrix: Array.from(EMBEDDING_DATA.candidateMatrix)
  };
}

/**
 * Classify a latency duration (ms) against Jakob Nielsen's 100ms / 1000ms interaction thresholds.
 * @param {number | null | undefined} ms
 * @returns {'<=100ms (instant)' | '<=1000ms (flow)' | '>1000ms (attention break)' | 'unmeasured'}
 */
export function classifyNielsenThreshold(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return 'unmeasured';
  const v = Number(ms);
  if (v <= 100) return '<=100ms (instant)';
  if (v <= 1000) return '<=1000ms (flow)';
  return '>1000ms (attention break)';
}

/**
 * Expose raw triage documents for optional Chrome Summarizer API execution.
 */
export function getTriageDocuments() {
  return TRIAGE_DOCUMENTS.map((d) => ({ ...d }));
}

/**
 * Clamp iteration count into safe deterministic bounds [1, 500].
 * @param {number | undefined} iterations
 * @param {number} fallback
 * @returns {number}
 */
function normalizeIterations(iterations, fallback) {
  if (iterations === undefined || iterations === null) return fallback;
  const n = Math.floor(Number(iterations));
  if (!Number.isFinite(n) || n < 1) return 1;
  if (n > 500) return 500;
  return n;
}

/**
 * Internal shared executor parameterized by the dot-product kernel function.
 * Guarantees JS CPU and Wasm linear memory execute identical workload semantics.
 *
 * @param {string} workloadId
 * @param {number | undefined} iterationsInput
 * @param {'js-cpu' | 'wasm-i32'} backend
 * @param {{ dotVec: (vecA: Int32Array, offsetA: number, vecB: Int32Array, offsetB: number, len: number) => number, runEmbeddingPass?: (query: Int32Array, matrix: Int32Array, dims: number, count: number) => { qNorm: number, dots: Int32Array, cNorms: Int32Array } }} kernel
 */
function executeWorkloadWithKernel(workloadId, iterationsInput, backend, kernel) {
  const workload = getWorkloadById(workloadId);
  const iterations = normalizeIterations(iterationsInput, workload.defaultIterations);
  const start = performance.now();

  let checksum = FNV_OFFSET_BASIS;
  let topLabel = '';
  let topScore = -Infinity;
  let matchedItems = 0;
  let primaryMetricName = '';
  let primaryMetricValue = 0;

  if (workloadId === 'doc-triage-2k') {
    const { bins, weightVec, docVectors } = TRIAGE_DATA;
    let totalScore = 0;

    for (let iter = 0; iter < iterations; iter++) {
      let iterTopScore = -Infinity;
      let iterTopId = '';
      let criticalCount = 0;

      for (let i = 0; i < docVectors.length; i++) {
        const doc = docVectors[i];
        const score = kernel.dotVec(doc.vec, 0, weightVec, 0, bins);
        checksum = fnvMixInt32(checksum, score);
        if (score >= 400) criticalCount++;
        if (score > iterTopScore) {
          iterTopScore = score;
          iterTopId = doc.id;
        }
        if (iter === iterations - 1) {
          totalScore = (totalScore + score) | 0;
        }
      }

      topLabel = iterTopId;
      topScore = iterTopScore;
      matchedItems = criticalCount;
    }

    primaryMetricName = 'aggregateTriageScore';
    primaryMetricValue = totalScore;
  } else if (workloadId === 'embedding-cosine-4k') {
    const { dims, candidateCount, queryVec, candidateMatrix, candidateLabels } = EMBEDDING_DATA;
    let bestCosineScaled = -10000;

    for (let iter = 0; iter < iterations; iter++) {
      let iterBestScaled = -10000;
      let iterBestLabel = '';
      let aboveThreshold = 0;

      if (kernel.runEmbeddingPass) {
        const pass = kernel.runEmbeddingPass(queryVec, candidateMatrix, dims, candidateCount);
        const qRoot = Math.sqrt(Math.max(1, pass.qNorm));
        for (let c = 0; c < candidateCount; c++) {
          const dot = pass.dots[c];
          const cNorm = pass.cNorms[c];
          const denom = Math.max(1, Math.trunc(qRoot * Math.sqrt(Math.max(1, cNorm))));
          const scaledCosine = Math.trunc((dot * 10000) / denom);
          checksum = fnvMixInt32(checksum, dot);
          checksum = fnvMixInt32(checksum, scaledCosine);
          if (scaledCosine >= 2000) aboveThreshold++;
          if (scaledCosine > iterBestScaled) {
            iterBestScaled = scaledCosine;
            iterBestLabel = candidateLabels[c];
          }
        }
      } else {
        const qNorm = kernel.dotVec(queryVec, 0, queryVec, 0, dims);
        const qRoot = Math.sqrt(Math.max(1, qNorm));
        for (let c = 0; c < candidateCount; c++) {
          const offset = c * dims;
          const dot = kernel.dotVec(queryVec, 0, candidateMatrix, offset, dims);
          const cNorm = kernel.dotVec(candidateMatrix, offset, candidateMatrix, offset, dims);
          const denom = Math.max(1, Math.trunc(qRoot * Math.sqrt(Math.max(1, cNorm))));
          const scaledCosine = Math.trunc((dot * 10000) / denom);
          checksum = fnvMixInt32(checksum, dot);
          checksum = fnvMixInt32(checksum, scaledCosine);
          if (scaledCosine >= 2000) aboveThreshold++;
          if (scaledCosine > iterBestScaled) {
            iterBestScaled = scaledCosine;
            iterBestLabel = candidateLabels[c];
          }
        }
      }

      bestCosineScaled = iterBestScaled;
      topLabel = iterBestLabel;
      topScore = iterBestScaled;
      matchedItems = aboveThreshold;
    }

    primaryMetricName = 'topCosineScaled1e4';
    primaryMetricValue = bestCosineScaled;
  } else if (workloadId === 'json-extract-batch') {
    const { dims, rawPayloads, weightVec } = JSON_EXTRACT_DATA;
    const featureVec = new Int32Array(dims);
    let totalPriorityScore = 0;

    for (let iter = 0; iter < iterations; iter++) {
      let iterTopScore = -Infinity;
      let iterTopId = '';
      let validCount = 0;

      for (let i = 0; i < rawPayloads.length; i++) {
        const parsed = JSON.parse(rawPayloads[i]);
        const isEdge = parsed.runtime === 'edge-worker' ? 1 : 0;
        const isWasm = parsed.runtime === 'wasm-i32' ? 1 : 0;
        const isGpu = parsed.runtime === 'webgpu' ? 1 : 0;
        const cold = parsed.coldStart ? 1 : 0;
        const hasLocalCache = Array.isArray(parsed.flags) && parsed.flags.includes('local-cache') ? 1 : 0;

        featureVec[0] = Math.trunc(parsed.payloadBytes / 64);
        featureVec[1] = cold;
        featureVec[2] = Math.trunc(parsed.rttMs * 10);
        featureVec[3] = Math.trunc(parsed.computeMs * 10);
        featureVec[4] = Math.trunc(parsed.tokens / 16);
        featureVec[5] = isWasm * 10;
        featureVec[6] = isGpu * 10;
        featureVec[7] = isEdge * 10;
        featureVec[8] = hasLocalCache * 10;
        featureVec[9] = parsed.rttMs > 20 ? 10 : 0;
        featureVec[10] = parsed.computeMs < 3 ? 10 : 0;
        featureVec[11] = parsed.tokens > 250 ? 10 : 0;
        featureVec[12] = cold && isEdge ? 10 : 0;
        featureVec[13] = !cold && !isEdge ? 10 : 0;
        featureVec[14] = Array.isArray(parsed.flags) ? parsed.flags.length : 0;
        featureVec[15] = (i & 3) + 1;

        const score = kernel.dotVec(featureVec, 0, weightVec, 0, dims);
        checksum = fnvMixInt32(checksum, score);
        if (typeof parsed.id === 'string' && parsed.payloadBytes > 0) validCount++;
        if (score > iterTopScore) {
          iterTopScore = score;
          iterTopId = parsed.id;
        }
        if (iter === iterations - 1) {
          totalPriorityScore = (totalPriorityScore + score) | 0;
        }
      }

      topLabel = iterTopId;
      topScore = iterTopScore;
      matchedItems = validCount;
    }

    primaryMetricName = 'aggregatePriorityScore';
    primaryMetricValue = totalPriorityScore;
  }

  const durationMs = Math.max(0.001, Number((performance.now() - start).toFixed(3)));
  const opsPerSecond = Math.round((iterations / (durationMs / 1000)) * 100) / 100;

  return {
    workloadId,
    backend,
    iterations,
    durationMs,
    opsPerSecond,
    checksum: formatChecksum(checksum),
    resultSummary: {
      primaryMetricName,
      primaryMetricValue,
      matchedItems,
      topLabel,
      topScore
    }
  };
}

/**
 * Execute a deterministic workload using pure JavaScript CPU execution.
 *
 * @param {string} workloadId
 * @param {number} [iterations]
 */
export function runJsCpuWorkload(workloadId, iterations) {
  return executeWorkloadWithKernel(workloadId, iterations, 'js-cpu', {
    dotVec: dotI32Js
  });
}

/**
 * Compile and instantiate the compact Wasm `dot_i32` module with reusable linear memory views.
 */
export async function instantiateWasmDotRunner() {
  const setupStart = performance.now();
  const bytes = buildWasmDotModule();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const exportsObj = instance.exports;
  const memory = /** @type {WebAssembly.Memory} */ (exportsObj.memory);
  const dot_i32 = /** @type {(ptrA: number, ptrB: number, len: number) => number} */ (exportsObj.dot_i32);

  // Pre-stage embedding buffers in linear memory at fixed offsets so the hot loop stays zero-copy.
  const embeddingQueryPtr = 0;
  const embeddingMatrixPtr = 4096;
  const scratchAPtr = 32768;
  const scratchBPtr = 40960;

  let cachedView = new Int32Array(memory.buffer);
  cachedView.set(EMBEDDING_DATA.queryVec, embeddingQueryPtr >> 2);
  cachedView.set(EMBEDDING_DATA.candidateMatrix, embeddingMatrixPtr >> 2);
  const coldSetupMs = Math.max(0.001, Number((performance.now() - setupStart).toFixed(3)));

  function getI32View() {
    if (cachedView.buffer !== memory.buffer) {
      cachedView = new Int32Array(memory.buffer);
    }
    return cachedView;
  }

  return {
    wasmBytesLength: bytes.byteLength,
    coldSetupMs,
    dot_i32,
    memory,
    runWorkload(workloadId, iterations) {
      const result = executeWorkloadWithKernel(workloadId, iterations, 'wasm-i32', {
        dotVec(vecA, offsetA, vecB, offsetB, len) {
          const i32View = getI32View();
          const idxA = scratchAPtr >> 2;
          const idxB = scratchBPtr >> 2;
          for (let i = 0; i < len; i++) {
            i32View[idxA + i] = vecA[offsetA + i];
            i32View[idxB + i] = vecB[offsetB + i];
          }
          return dot_i32(scratchAPtr, scratchBPtr, len);
        },
        runEmbeddingPass(_query, _matrix, dims, count) {
          const qNorm = dot_i32(embeddingQueryPtr, embeddingQueryPtr, dims);
          const dots = new Int32Array(count);
          const cNorms = new Int32Array(count);
          for (let c = 0; c < count; c++) {
            const ptrC = embeddingMatrixPtr + c * dims * 4;
            dots[c] = dot_i32(embeddingQueryPtr, ptrC, dims);
            cNorms[c] = dot_i32(ptrC, ptrC, dims);
          }
          return { qNorm, dots, cNorms };
        }
      });
      return {
        ...result,
        coldSetupMs
      };
    }
  };
}

/**
 * Build deterministic checksum and result summary from precomputed embedding dots & norms
 * (used by WebGPU compute shader path after GPU buffer readback).
 *
 * @param {number} iterations
 * @param {number} qNorm
 * @param {Int32Array} dots
 * @param {Int32Array} cNorms
 * @param {number} durationMs
 * @param {number | null} [coldSetupMs]
 */
export function scoreEmbeddingFromArrays(iterations, qNorm, dots, cNorms, durationMs, coldSetupMs = null) {
  const postStart = performance.now();
  const { candidateCount, candidateLabels } = EMBEDDING_DATA;
  let checksum = FNV_OFFSET_BASIS;
  let bestCosineScaled = -10000;
  let topLabel = '';
  let matchedItems = 0;
  const qRoot = Math.sqrt(Math.max(1, qNorm));

  for (let iter = 0; iter < iterations; iter++) {
    let iterBestScaled = -10000;
    let iterBestLabel = '';
    let aboveThreshold = 0;

    for (let c = 0; c < candidateCount; c++) {
      const dot = dots[c];
      const cNorm = cNorms[c];
      const denom = Math.max(1, Math.trunc(qRoot * Math.sqrt(Math.max(1, cNorm))));
      const scaledCosine = Math.trunc((dot * 10000) / denom);
      checksum = fnvMixInt32(checksum, dot);
      checksum = fnvMixInt32(checksum, scaledCosine);
      if (scaledCosine >= 2000) aboveThreshold++;
      if (scaledCosine > iterBestScaled) {
        iterBestScaled = scaledCosine;
        iterBestLabel = candidateLabels[c];
      }
    }

    bestCosineScaled = iterBestScaled;
    topLabel = iterBestLabel;
    matchedItems = aboveThreshold;
  }

  const postProcessMs = Math.max(0, performance.now() - postStart);
  const safeDuration = Math.max(0.001, Number((durationMs + postProcessMs).toFixed(3)));
  const safeColdSetup =
    coldSetupMs !== null && coldSetupMs !== undefined && Number.isFinite(Number(coldSetupMs))
      ? Math.max(0.001, Number(Number(coldSetupMs).toFixed(3)))
      : null;
  return {
    workloadId: 'embedding-cosine-4k',
    backend: 'webgpu-compute',
    iterations,
    durationMs: safeDuration,
    postProcessMs: Number(postProcessMs.toFixed(3)),
    coldSetupMs: safeColdSetup,
    opsPerSecond: Math.round((iterations / (safeDuration / 1000)) * 100) / 100,
    checksum: formatChecksum(checksum),
    resultSummary: {
      primaryMetricName: 'topCosineScaled1e4',
      primaryMetricValue: bestCosineScaled,
      matchedItems,
      topLabel,
      topScore: bestCosineScaled
    }
  };
}

/**
 * Build a portable JSON telemetry profile summarizing capability probes, execution runs,
 * checksum parity, and local vs. round-trip Edge Worker latency comparison.
 *
 * @param {{
 *   userAgent?: string,
 *   capabilities?: Record<string, { supported?: boolean, status?: string, detail?: string }>,
 *   results?: Array<Record<string, any>>
 * }} input
 */
export function summarizeBenchProfile({ userAgent = 'unknown', capabilities = {}, results = [] } = {}) {
  const probeKeys = ['webgpu', 'webnn', 'promptApi', 'summarizerApi', 'wasm'];
  const normalizedCapabilities = {};
  let supportedCount = 0;

  for (const key of probeKeys) {
    const raw = capabilities && typeof capabilities === 'object' ? capabilities[key] : undefined;
    const supported = Boolean(raw && raw.supported);
    if (supported) supportedCount++;
    normalizedCapabilities[key] = {
      supported,
      status: raw && typeof raw.status === 'string'
        ? raw.status
        : supported
          ? 'Supported'
          : 'Not exposed in this browser',
      detail: raw && typeof raw.detail === 'string' ? raw.detail : ''
    };
  }

  const normalizedResults = Array.isArray(results)
    ? results
        .filter((r) => r && typeof r === 'object' && typeof r.workloadId === 'string')
        .map((r) => ({
          workloadId: String(r.workloadId),
          backend: String(r.backend || 'unknown'),
          iterations: Number(r.iterations || 0),
          durationMs: Number(r.durationMs || 0),
          coldSetupMs: r.coldSetupMs !== undefined && r.coldSetupMs !== null ? Number(r.coldSetupMs) : null,
          edgeComputeMs: r.edgeComputeMs !== undefined && r.edgeComputeMs !== null ? Number(r.edgeComputeMs) : null,
          edgeComputeClamped: Boolean(r.edgeComputeClamped),
          uploadPayloadBytes:
            r.uploadPayloadBytes !== undefined && r.uploadPayloadBytes !== null ? Number(r.uploadPayloadBytes) : null,
          uploadMode: typeof r.uploadMode === 'string' ? r.uploadMode : null,
          payloadBytes: r.payloadBytes !== undefined && r.payloadBytes !== null ? Number(r.payloadBytes) : null,
          colo: typeof r.colo === 'string' ? r.colo : null,
          opsPerSecond: Number(r.opsPerSecond || 0),
          checksum: String(r.checksum || ''),
          resultSummary: r.resultSummary || null
        }))
    : [];

  // Verify checksum parity across deterministic backends per workloadId (requires >= 2 backends to count as verified).
  const expectedByWorkload = new Map();
  const countByWorkload = new Map();
  const mismatches = [];

  for (const row of normalizedResults) {
    if (
      !row.checksum ||
      row.checksum === 'non-deterministic' ||
      row.backend === 'chrome-summarizer' ||
      row.backend === 'chrome-language-model' ||
      row.backend === 'webnn-graph'
    ) {
      continue;
    }
    if (!expectedByWorkload.has(row.workloadId)) {
      expectedByWorkload.set(row.workloadId, row.checksum);
      countByWorkload.set(row.workloadId, 1);
    } else {
      countByWorkload.set(row.workloadId, (countByWorkload.get(row.workloadId) || 0) + 1);
      const expected = expectedByWorkload.get(row.workloadId);
      if (expected !== row.checksum) {
        mismatches.push({
          workloadId: row.workloadId,
          backend: row.backend,
          expectedChecksum: expected,
          actualChecksum: row.checksum
        });
      }
    }
  }

  let workloadsVerified = 0;
  for (const count of countByWorkload.values()) {
    if (count >= 2) workloadsVerified++;
  }

  const localRuns = normalizedResults.filter(
    (r) =>
      r.backend !== 'edge-worker-rtt' &&
      r.backend !== 'chrome-summarizer' &&
      r.backend !== 'chrome-language-model' &&
      r.backend !== 'webnn-graph' &&
      r.durationMs > 0
  );
  const edgeRuns = normalizedResults.filter((r) => r.backend === 'edge-worker-rtt' && r.durationMs > 0);
  const jsRuns = normalizedResults.filter((r) => r.backend === 'js-cpu' && r.durationMs > 0);
  const wasmRuns = normalizedResults.filter((r) => r.backend === 'wasm-i32' && r.durationMs > 0);

  let fastestLocal = null;
  for (const run of localRuns) {
    if (!fastestLocal || run.durationMs < fastestLocal.durationMs) {
      fastestLocal = run;
    }
  }

  const latestEdge = edgeRuns.length > 0 ? edgeRuns[edgeRuns.length - 1] : null;
  const latestJs = jsRuns.length > 0 ? jsRuns[jsRuns.length - 1] : null;
  const latestWasm = wasmRuns.length > 0 ? wasmRuns[wasmRuns.length - 1] : null;

  const fastestLocalDurationMs = fastestLocal ? fastestLocal.durationMs : null;
  const fastestLocalColdSetupMs = fastestLocal && fastestLocal.coldSetupMs !== null ? fastestLocal.coldSetupMs : 0;
  const fastestLocalColdTotalMs =
    fastestLocalDurationMs !== null ? Number((fastestLocalDurationMs + fastestLocalColdSetupMs).toFixed(3)) : null;

  const edgeRoundTripMs = latestEdge ? latestEdge.durationMs : null;
  const edgeComputeMs = latestEdge && latestEdge.edgeComputeMs !== null ? latestEdge.edgeComputeMs : null;
  const edgeComputeClamped = Boolean(latestEdge && (latestEdge.edgeComputeClamped || (edgeComputeMs !== null && edgeComputeMs <= 0.001)));
  const networkOverheadMs =
    edgeRoundTripMs !== null && edgeComputeMs !== null
      ? Math.max(0, Number((edgeRoundTripMs - (edgeComputeClamped ? 0 : edgeComputeMs)).toFixed(3)))
      : null;

  const localVsEdgeSpeedup =
    fastestLocalDurationMs && edgeRoundTripMs
      ? Number((edgeRoundTripMs / fastestLocalDurationMs).toFixed(2))
      : null;

  const localColdVsEdgeSpeedup =
    fastestLocalColdTotalMs && edgeRoundTripMs
      ? Number((edgeRoundTripMs / fastestLocalColdTotalMs).toFixed(2))
      : null;

  const coldSetupErasesLocalWin =
    fastestLocalDurationMs !== null &&
    fastestLocalColdTotalMs !== null &&
    edgeRoundTripMs !== null &&
    fastestLocalDurationMs <= edgeRoundTripMs &&
    fastestLocalColdTotalMs > edgeRoundTripMs;

  const wasmSpeedupVsJs =
    latestJs && latestWasm && latestWasm.durationMs > 0
      ? Number((latestJs.durationMs / latestWasm.durationMs).toFixed(2))
      : null;

  const localWarmNielsenTier = classifyNielsenThreshold(fastestLocalDurationMs);
  const localColdNielsenTier = classifyNielsenThreshold(fastestLocalColdTotalMs);
  const edgeNielsenTier = classifyNielsenThreshold(edgeRoundTripMs);

  let verdict = 'No benchmark runs recorded yet.';
  if (fastestLocal && latestEdge && fastestLocalColdTotalMs !== null) {
    const setupNote =
      fastestLocal.coldSetupMs !== null ? ` + ${fastestLocal.coldSetupMs.toFixed(2)} ms cold setup = ${fastestLocalColdTotalMs.toFixed(2)} ms cold total` : '';
    const clampedNote = edgeComputeClamped ? ' (CF Worker CPU clock clamped <1 ms)' : '';
    if (fastestLocalColdTotalMs <= latestEdge.durationMs) {
      verdict = `Local ${fastestLocal.backend} completed in ${fastestLocal.durationMs.toFixed(2)} ms warm${setupNote} [${localColdNielsenTier}] vs ${latestEdge.durationMs.toFixed(2)} ms Edge RTT [${edgeNielsenTier}] (${localVsEdgeSpeedup}x warm / ${localColdVsEdgeSpeedup}x cold-total lower latency${clampedNote}).`;
    } else if (fastestLocal.durationMs <= latestEdge.durationMs) {
      verdict = `Falsification signal: cold setup (${fastestLocalColdSetupMs.toFixed(2)} ms) pushes ${fastestLocal.backend} first-run total to ${fastestLocalColdTotalMs.toFixed(2)} ms [${localColdNielsenTier}], exceeding ${latestEdge.durationMs.toFixed(2)} ms Edge RTT [${edgeNielsenTier}] despite ${fastestLocal.durationMs.toFixed(2)} ms warm execution${clampedNote}.`;
    } else {
      const edgeAdvantage = Number((fastestLocal.durationMs / latestEdge.durationMs).toFixed(2));
      verdict = `Local ${fastestLocal.backend} took ${fastestLocal.durationMs.toFixed(2)} ms warm (${fastestLocalColdTotalMs.toFixed(2)} ms cold total, ${localColdNielsenTier}) vs ${latestEdge.durationMs.toFixed(2)} ms Edge RTT (Edge was ${edgeAdvantage}x faster on this run${clampedNote}).`;
    }
  } else if (fastestLocal && fastestLocalColdTotalMs !== null) {
    verdict = `Local ${fastestLocal.backend} completed in ${fastestLocal.durationMs.toFixed(2)} ms warm (${fastestLocalColdTotalMs.toFixed(2)} ms cold total, ${localColdNielsenTier}) across ${fastestLocal.iterations} iterations.`;
  } else if (latestEdge) {
    verdict = `Edge Worker RTT measured ${latestEdge.durationMs.toFixed(2)} ms [${edgeNielsenTier}] (${edgeComputeClamped ? 'worker clock clamped' : `${latestEdge.edgeComputeMs ?? 'n/a'} ms worker compute`}).`;
  }

  return {
    schemaVersion: '1.1.0',
    generatedAt: new Date().toISOString(),
    userAgent: String(userAgent || 'unknown'),
    capabilities: {
      ...normalizedCapabilities,
      supportedCount,
      totalProbed: probeKeys.length
    },
    results: normalizedResults,
    consistency: {
      allChecksumsMatch: mismatches.length === 0,
      workloadsVerified,
      mismatches
    },
    summary: {
      totalRuns: normalizedResults.length,
      localRuns: localRuns.length,
      edgeRuns: edgeRuns.length,
      fastestLocalBackend: fastestLocal ? fastestLocal.backend : null,
      fastestLocalDurationMs,
      fastestLocalColdSetupMs: fastestLocal ? fastestLocalColdSetupMs : null,
      fastestLocalColdTotalMs,
      jsBaselineMs: latestJs ? latestJs.durationMs : null,
      wasmSpeedupVsJs,
      edgeRoundTripMs,
      edgeComputeMs,
      edgeComputeClamped,
      networkOverheadMs,
      localVsEdgeSpeedup,
      localColdVsEdgeSpeedup,
      coldSetupErasesLocalWin,
      nielsenThresholds: {
        instantMs: 100,
        flowMs: 1000,
        localWarmTier: localWarmNielsenTier,
        localColdTier: localColdNielsenTier,
        edgeTier: edgeNielsenTier
      },
      verdict
    }
  };
}
