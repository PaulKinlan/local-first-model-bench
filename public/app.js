import {
  BENCH_WORKLOADS,
  buildScaledEmbeddingBuffers,
  buildWasmDotModule,
  classifyNielsenThreshold,
  dotI32Js,
  getEmbeddingBuffers,
  getPublicWorkloads,
  getTriageDocuments,
  instantiateWasmDotRunner,
  runJsCpuWorkload,
  scoreEmbeddingFromArrays,
  serializeWorkloadPayload,
  summarizeBenchProfile
} from '/lib/bench-suite.js';
import { highlightElement } from '/lib/syntax-highlight.js';

/** @typedef {import('/lib/bench-suite.js').BenchmarkRunResult} BenchmarkRunResult */
/** @typedef {import('/lib/bench-suite.js').BenchProfileSummary} BenchProfileSummary */
/** @typedef {import('/lib/bench-suite.js').CapabilityProbeEntry} CapabilityProbeEntry */
/** @typedef {import('/lib/syntax-highlight.js').HighlightLanguage} HighlightLanguage */

const WGSL_EMBEDDING_SHADER = /* wgsl */ `
struct Params {
  dims: u32,
  candidateCount: u32,
  iterations: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> queryVec: array<i32>;
@group(0) @binding(2) var<storage, read> candidateMatrix: array<i32>;
@group(0) @binding(3) var<storage, read_write> results: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.candidateCount + 1u) {
    return;
  }

  var finalAcc: i32 = 0;
  var finalNorm: i32 = 0;
  var iterChecksum: i32 = 0;

  // Non-eliminable loop: every iteration folds into iterChecksum, which is written to results.
  for (var iter: u32 = 0u; iter < params.iterations; iter = iter + 1u) {
    if (idx == params.candidateCount) {
      var qAcc: i32 = 0;
      for (var d: u32 = 0u; d < params.dims; d = d + 1u) {
        let q = queryVec[d];
        qAcc = qAcc + (q * q);
      }
      finalAcc = qAcc;
      iterChecksum = iterChecksum ^ (qAcc + i32(iter));
    } else {
      var dotAcc: i32 = 0;
      var normAcc: i32 = 0;
      let base = idx * params.dims;
      for (var d: u32 = 0u; d < params.dims; d = d + 1u) {
        let q = queryVec[d];
        let c = candidateMatrix[base + d];
        dotAcc = dotAcc + (q * c);
        normAcc = normAcc + (c * c);
      }
      finalAcc = dotAcc;
      finalNorm = normAcc;
      iterChecksum = iterChecksum ^ (dotAcc + normAcc + i32(iter));
    }
  }

  if (idx == params.candidateCount) {
    results[params.candidateCount * 2u] = finalAcc;
    results[params.candidateCount * 2u + 1u] = iterChecksum;
  } else {
    results[idx] = finalAcc;
    results[params.candidateCount + idx] = finalNorm;
    results[params.candidateCount * 2u + 2u + idx] = iterChecksum;
  }
}
`;

const WORKGROUP_SIZE = 64;
const SWEEP_CANDIDATE_COUNTS = [16, 256, 2048, 8192];

/**
 * @template T
 * @param {string} id
 * @param {{ new (...args: any[]): T }} ctor
 * @returns {T}
 */
function requireEl(id, ctor) {
  const node = document.getElementById(id);
  if (!(node instanceof ctor)) {
    throw new Error(`Missing required element #${id}`);
  }
  return node;
}

/** @type {any} */
const g = globalThis;

/**
 * @type {{
 *   capabilities: Record<string, CapabilityProbeEntry>,
 *   gpuAdapter: any,
 *   gpuDevice: any,
 *   gpuPipeline: any,
 *   gpuColdSetupMs: number | null,
 *   wasmRunner: Awaited<ReturnType<typeof instantiateWasmDotRunner>> | null,
 *   results: BenchmarkRunResult[],
 *   wireEvents: Array<Record<string, unknown>>,
 *   workloadsMeta: unknown,
 *   lastProfile: BenchProfileSummary | null,
 *   isRunning: boolean
 * }}
 */
const state = {
  capabilities: {},
  gpuAdapter: null,
  gpuDevice: null,
  gpuPipeline: null,
  gpuColdSetupMs: null,
  wasmRunner: null,
  results: [],
  wireEvents: [],
  workloadsMeta: null,
  lastProfile: null,
  isRunning: false
};

const dom = {
  btnProbe: requireEl('btn-probe', HTMLButtonElement),
  btnRace: requireEl('btn-race', HTMLButtonElement),
  btnGpuSweep: requireEl('btn-gpu-sweep', HTMLButtonElement),
  btnExport: requireEl('btn-export', HTMLButtonElement),
  btnPromptApi: requireEl('btn-prompt-api', HTMLButtonElement),
  btnWebNn: requireEl('btn-webnn', HTMLButtonElement),
  btnSummarizer: requireEl('btn-summarizer', HTMLButtonElement),
  btnCopyJson: requireEl('btn-copy-json', HTMLButtonElement),
  badgePromptFallback: requireEl('badge-prompt-fallback', HTMLElement),
  badgeWebNnFallback: requireEl('badge-webnn-fallback', HTMLElement),
  badgeSummarizerFallback: requireEl('badge-summarizer-fallback', HTMLElement),
  workloadSelect: requireEl('workload-select', HTMLSelectElement),
  iterationsInput: requireEl('iterations-input', HTMLInputElement),
  uploadPayloadToggle: requireEl('upload-payload-toggle', HTMLInputElement),
  uploadModeHint: requireEl('upload-mode-hint', HTMLElement),
  workloadDescription: requireEl('workload-description', HTMLElement),
  probeSummaryBadge: requireEl('probe-summary-badge', HTMLElement),
  probeGrid: requireEl('probe-grid', HTMLElement),
  parityBadge: requireEl('parity-badge', HTMLElement),
  kpiStrip: requireEl('kpi-strip', HTMLElement),
  chartContainer: requireEl('chart-container', HTMLElement),
  resultsTbody: requireEl('results-tbody', HTMLElement),
  gpuSweepCard: requireEl('gpu-sweep-card', HTMLElement),
  gpuSweepBadge: requireEl('gpu-sweep-badge', HTMLElement),
  gpuSweepSummary: requireEl('gpu-sweep-summary', HTMLElement),
  gpuSweepTbody: requireEl('gpu-sweep-tbody', HTMLElement),
  aiRuntimeCard: requireEl('ai-runtime-card', HTMLElement),
  aiRuntimeTitle: requireEl('ai-runtime-title', HTMLElement),
  aiRuntimeMeta: requireEl('ai-runtime-meta', HTMLElement),
  aiRuntimeText: requireEl('ai-runtime-text', HTMLElement),
  jsonProfileCode: requireEl('json-profile-code', HTMLElement),
  wireLogCode: requireEl('wire-log-code', HTMLElement),
  kernelSourceCode: requireEl('kernel-source-code', HTMLElement)
};

/**
 * Embed mode (?embed=1) + rAF-throttled ResizeObserver height bridge.
 */
function initEmbedBridge() {
  const params = new URLSearchParams(window.location.search);
  const isEmbed = params.get('embed') === '1';
  if (isEmbed) {
    document.documentElement.dataset.embed = '1';
  }
  if (!isEmbed && window.self === window.top) return;

  let rafId = 0;
  let lastHeight = 0;

  const postHeight = () => {
    rafId = 0;
    const height = Math.ceil(document.documentElement.scrollHeight);
    if (height > 0 && height !== lastHeight) {
      lastHeight = height;
      try {
        window.parent.postMessage({ type: 'aifocus:lab-height', height }, '*');
      } catch {
        // Ignore cross-origin messaging errors when parent is unavailable
      }
    }
  };

  const scheduleMeasure = () => {
    if (!rafId) {
      rafId = window.requestAnimationFrame(postHeight);
    }
  };

  if (typeof ResizeObserver === 'function') {
    const observer = new ResizeObserver(scheduleMeasure);
    observer.observe(document.documentElement);
    if (document.body) observer.observe(document.body);
  }
  window.addEventListener('load', scheduleMeasure);
  scheduleMeasure();
}

/** @param {Node} node */
function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

/**
 * @param {string} tag
 * @param {string} [className]
 * @param {string | number | null} [text]
 * @returns {HTMLElement}
 */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

/** @param {number | null | undefined} val */
function formatMs(val) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return '—';
  const n = Number(val);
  return n < 10 ? n.toFixed(3) : n.toFixed(2);
}

/** @param {Record<string, unknown>} entry */
function appendWireEvent(entry) {
  state.wireEvents.unshift(entry);
  if (state.wireEvents.length > 8) state.wireEvents.length = 8;
  highlightElement(dom.wireLogCode, JSON.stringify(state.wireEvents, null, 2), 'json');
}

function highlightStaticCodeBlocks() {
  const blocks = document.querySelectorAll('pre.blueprint-code code');
  for (const codeEl of blocks) {
    if (codeEl instanceof HTMLElement) {
      const lang = /** @type {HighlightLanguage} */ (codeEl.dataset.lang || 'auto');
      highlightElement(codeEl, codeEl.textContent || '', lang);
    }
  }
}

function renderKernelInspector() {
  const wasmBytes = buildWasmDotModule();
  const hexBytes = Array.from(wasmBytes)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join(' ');

  const text = [
    `// Compiled WebAssembly Binary (${wasmBytes.byteLength} bytes, version 1)`,
    `// Exports: memory (4 pages / 256 KiB), dot_i32(ptrA: i32, ptrB: i32, len: i32) -> i32`,
    `WASM_HEX = "${hexBytes}"`,
    '',
    '// Persistent-device WebGPU WGSL Compute Kernel (@workgroup_size(64), non-eliminable loop):',
    WGSL_EMBEDDING_SHADER.trim()
  ].join('\n');

  highlightElement(dom.kernelSourceCode, text, 'wgsl');
}

function updateUploadHint() {
  const id = dom.workloadSelect.value;
  const w = BENCH_WORKLOADS[id];
  if (!w) return;
  if (dom.uploadPayloadToggle.checked) {
    dom.uploadModeHint.textContent = `Full-payload upload enabled: serializes real ${w.label} data (~${w.payloadBytes.toLocaleString()}+ B) in POST body.`;
  } else {
    dom.uploadModeHint.textContent = 'ID-only mode: sends ~45 B { workloadId, iterations }; Worker uses server-resident corpus.';
  }
}

function updateWorkloadDescription() {
  const id = dom.workloadSelect.value;
  const w = BENCH_WORKLOADS[id];
  if (!w) return;
  dom.iterationsInput.value = String(w.defaultIterations);
  dom.workloadDescription.textContent =
    `${w.description} Local corpus size: ${w.payloadBytes.toLocaleString()} bytes across ${w.itemCount} items (${w.vectorDims} vector dims).`;
  updateUploadHint();
}

/**
 * @param {HTMLElement} badgeEl
 * @param {string} text
 * @param {'ok' | 'warn' | 'neutral' | 'danger'} tone
 */
function setFallbackBadge(badgeEl, text, tone) {
  badgeEl.textContent = text;
  badgeEl.className = `badge badge-${tone}`;
}

async function probeCapabilities() {
  /** @type {Record<string, CapabilityProbeEntry>} */
  const probes = {};

  // 1. WebGPU
  try {
    const gpu = /** @type {any} */ (navigator).gpu;
    if (gpu && typeof gpu.requestAdapter === 'function') {
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        state.gpuAdapter = adapter;
        const info = adapter.info || {};
        const descParts = [info.vendor, info.architecture, info.device, info.description].filter(Boolean);
        probes.webgpu = {
          supported: true,
          status: 'Supported',
          expr: 'navigator.gpu?.requestAdapter()',
          detail: descParts.length > 0 ? `Adapter: ${descParts.join(' / ')}` : 'GPUAdapter acquired'
        };
      } else {
        state.gpuAdapter = null;
        probes.webgpu = {
          supported: false,
          status: 'Not exposed in this browser',
          expr: 'navigator.gpu?.requestAdapter()',
          detail: 'navigator.gpu present, but requestAdapter() returned null'
        };
      }
    } else {
      state.gpuAdapter = null;
      probes.webgpu = {
        supported: false,
        status: 'Not exposed in this browser',
        expr: 'navigator.gpu?.requestAdapter()',
        detail: 'navigator.gpu is undefined'
      };
    }
  } catch (err) {
    state.gpuAdapter = null;
    probes.webgpu = {
      supported: false,
      status: 'Not exposed in this browser',
      expr: 'navigator.gpu?.requestAdapter()',
      detail: err instanceof Error ? err.message : String(err)
    };
  }

  // 2. WebNN
  const ml = /** @type {any} */ (navigator).ml;
  const hasWebNn = Boolean(ml && typeof ml.createContext === 'function');
  probes.webnn = {
    supported: hasWebNn,
    ready: hasWebNn,
    status: hasWebNn ? 'Supported' : 'Not exposed in this browser',
    expr: 'navigator.ml?.createContext',
    detail: hasWebNn
      ? 'navigator.ml.createContext() exposed — click Run WebNN Graph to execute matmul+relu'
      : 'navigator.ml is not defined in this runtime (fallback: Wasm / JS CPU)'
  };
  dom.btnWebNn.disabled = !hasWebNn;
  setFallbackBadge(
    dom.badgeWebNnFallback,
    hasWebNn ? 'WebNN ready (matmul + relu)' : 'Fallback: WebNN not exposed',
    hasWebNn ? 'ok' : 'neutral'
  );

  // 3. Chrome Built-in LanguageModel (Prompt API)
  try {
    const promptApi = g.LanguageModel || g.ai?.languageModel;
    if (promptApi) {
      let availability = 'exposed';
      if (typeof promptApi.availability === 'function') {
        availability = await promptApi.availability();
      } else if (typeof promptApi.capabilities === 'function') {
        const cap = await promptApi.capabilities();
        availability = cap?.available || 'exposed';
      }
      const ready = availability === 'available' || availability === 'readily';
      probes.promptApi = {
        supported: ready || availability === 'downloadable' || availability === 'after-download',
        ready,
        status: ready ? 'Supported' : `Exposed (${availability})`,
        expr: 'globalThis.LanguageModel || globalThis.ai?.languageModel',
        detail: `availability() returned "${availability}"`
      };
      dom.btnPromptApi.disabled = !ready;
      setFallbackBadge(
        dom.badgePromptFallback,
        ready ? 'LanguageModel available' : `Fallback: LanguageModel ${availability}`,
        ready ? 'ok' : 'warn'
      );
    } else {
      probes.promptApi = {
        supported: false,
        ready: false,
        status: 'Not exposed in this browser',
        expr: 'globalThis.LanguageModel || globalThis.ai?.languageModel',
        detail: 'Neither global LanguageModel nor ai.languageModel exposed'
      };
      dom.btnPromptApi.disabled = true;
      setFallbackBadge(dom.badgePromptFallback, 'Fallback: LanguageModel not exposed', 'neutral');
    }
  } catch (err) {
    probes.promptApi = {
      supported: false,
      ready: false,
      status: 'Not exposed in this browser',
      expr: 'globalThis.LanguageModel || globalThis.ai?.languageModel',
      detail: err instanceof Error ? err.message : String(err)
    };
    dom.btnPromptApi.disabled = true;
    setFallbackBadge(dom.badgePromptFallback, 'Fallback: LanguageModel probe error', 'neutral');
  }

  // 4. Chrome Built-in Summarizer API
  try {
    const summarizerApi = g.Summarizer || g.ai?.summarizer;
    if (summarizerApi) {
      let availability = 'exposed';
      if (typeof summarizerApi.availability === 'function') {
        availability = await summarizerApi.availability();
      } else if (typeof summarizerApi.capabilities === 'function') {
        const cap = await summarizerApi.capabilities();
        availability = cap?.available || 'exposed';
      }
      const ready = availability === 'available' || availability === 'readily';
      probes.summarizerApi = {
        supported: ready || availability === 'downloadable' || availability === 'after-download',
        ready,
        status: ready ? 'Supported' : `Exposed (${availability})`,
        expr: 'globalThis.Summarizer || globalThis.ai?.summarizer',
        detail: `availability() returned "${availability}"`
      };
      dom.btnSummarizer.disabled = !ready;
      setFallbackBadge(
        dom.badgeSummarizerFallback,
        ready ? 'Summarizer available' : `Fallback: Summarizer ${availability}`,
        ready ? 'ok' : 'warn'
      );
    } else {
      probes.summarizerApi = {
        supported: false,
        ready: false,
        status: 'Not exposed in this browser',
        expr: 'globalThis.Summarizer || globalThis.ai?.summarizer',
        detail: 'Neither global Summarizer nor ai.summarizer exposed'
      };
      dom.btnSummarizer.disabled = true;
      setFallbackBadge(dom.badgeSummarizerFallback, 'Fallback: Summarizer not exposed', 'neutral');
    }
  } catch (err) {
    probes.summarizerApi = {
      supported: false,
      ready: false,
      status: 'Not exposed in this browser',
      expr: 'globalThis.Summarizer || globalThis.ai?.summarizer',
      detail: err instanceof Error ? err.message : String(err)
    };
    dom.btnSummarizer.disabled = true;
    setFallbackBadge(dom.badgeSummarizerFallback, 'Fallback: Summarizer probe error', 'neutral');
  }

  // 5. WebAssembly
  try {
    if (typeof WebAssembly === 'object' && typeof WebAssembly.instantiate === 'function') {
      if (!state.wasmRunner) {
        state.wasmRunner = await instantiateWasmDotRunner();
      }
      probes.wasm = {
        supported: true,
        status: 'Supported',
        expr: 'WebAssembly.instantiate(buildWasmDotModule())',
        detail: `Validated ${state.wasmRunner.wasmBytesLength}-byte module (${formatMs(state.wasmRunner.coldSetupMs)} ms cold setup, cached Int32Array view)`
      };
    } else {
      probes.wasm = {
        supported: false,
        status: 'Not exposed in this browser',
        expr: 'typeof WebAssembly',
        detail: 'WebAssembly runtime unavailable'
      };
    }
  } catch (err) {
    probes.wasm = {
      supported: false,
      status: 'Blocked by CSP or runtime',
      expr: 'WebAssembly.instantiate(buildWasmDotModule())',
      detail: err instanceof Error ? err.message : String(err)
    };
  }

  state.capabilities = probes;
  renderProbeCards();
  updateProfileInspector();
}

/**
 * @param {boolean | undefined} supported
 * @param {string | undefined} status
 */
function badgeClassForStatus(supported, status = '') {
  if (supported && status.includes('Benchmarked')) return 'badge badge-ok';
  if (supported && status.startsWith('Supported')) return 'badge badge-ok';
  if (status.startsWith('Exposed')) return 'badge badge-warn';
  return 'badge badge-neutral';
}

function renderProbeCards() {
  /** @type {Array<[string, CapabilityProbeEntry | undefined]>} */
  const entries = [
    ['WebGPU', state.capabilities.webgpu],
    ['WebNN', state.capabilities.webnn],
    ['Chrome LanguageModel', state.capabilities.promptApi],
    ['Chrome Summarizer', state.capabilities.summarizerApi],
    ['WebAssembly', state.capabilities.wasm]
  ];

  clearChildren(dom.probeGrid);
  let supportedCount = 0;

  for (const [label, probe] of entries) {
    if (!probe) continue;
    if (probe.supported) supportedCount++;

    const card = el('article', 'probe-card');
    const head = el('div', 'probe-head');
    head.appendChild(el('span', 'probe-title', label));
    head.appendChild(el('span', badgeClassForStatus(probe.supported, probe.status), probe.status || 'Unknown'));

    const expr = el('div', 'probe-expr', probe.expr || '');
    const detail = el('p', 'probe-detail', probe.detail || '');

    card.appendChild(head);
    card.appendChild(expr);
    card.appendChild(detail);
    dom.probeGrid.appendChild(card);
  }

  dom.probeSummaryBadge.textContent = `${supportedCount} of ${entries.length} capabilities exposed`;
  dom.probeSummaryBadge.className = supportedCount >= 2 ? 'badge badge-ok' : 'badge badge-warn';
}

/**
 * Acquire and cache a persistent GPUDevice + compiled WGSL compute pipeline once.
 */
async function ensurePersistentWebGpu() {
  if (!state.gpuAdapter) return null;
  if (state.gpuDevice && state.gpuPipeline) {
    return {
      device: state.gpuDevice,
      pipeline: state.gpuPipeline,
      coldSetupMs: state.gpuColdSetupMs ?? 0,
      reused: true
    };
  }

  const setupStart = performance.now();
  const device = await state.gpuAdapter.requestDevice();
  device.lost?.then(() => {
    state.gpuDevice = null;
    state.gpuPipeline = null;
    state.gpuColdSetupMs = null;
  });

  const shaderModule = device.createShaderModule({ code: WGSL_EMBEDDING_SHADER });
  const pipeline = await device.createComputePipelineAsync({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' }
  });
  const coldSetupMs = Math.max(0.001, Number((performance.now() - setupStart).toFixed(3)));

  state.gpuDevice = device;
  state.gpuPipeline = pipeline;
  state.gpuColdSetupMs = coldSetupMs;
  return { device, pipeline, coldSetupMs, reused: false };
}

/**
 * Execute the multi-workgroup non-eliminable WGSL embedding kernel on the persistent GPUDevice.
 * @param {number} dims
 * @param {number} candidateCount
 * @param {Int32Array} queryVec
 * @param {Int32Array} candidateMatrix
 * @param {number} iterations
 */
async function dispatchWebGpuMatrix(dims, candidateCount, queryVec, candidateMatrix, iterations) {
  const ctx = await ensurePersistentWebGpu();
  if (!ctx) return null;
  const { device, pipeline, coldSetupMs, reused } = ctx;
  const GPUBufferUsageObj = g.GPUBufferUsage;
  const GPUMapModeObj = g.GPUMapMode;
  /** @type {any[]} */
  const buffersToDestroy = [];

  try {
    device.pushErrorScope('validation');
    const paramsArray = new Uint32Array([dims, candidateCount, iterations, 0]);
    // Layout: [dots (N), norms (N), qNorm (1), qChecksum (1), candidateChecksums (N)]
    const resultWordCount = candidateCount * 3 + 2;
    const resultByteLength = resultWordCount * 4;

    const uniformBuf = device.createBuffer({
      size: paramsArray.byteLength,
      usage: GPUBufferUsageObj.UNIFORM | GPUBufferUsageObj.COPY_DST
    });
    const queryBuf = device.createBuffer({
      size: queryVec.byteLength,
      usage: GPUBufferUsageObj.STORAGE | GPUBufferUsageObj.COPY_DST
    });
    const matrixBuf = device.createBuffer({
      size: candidateMatrix.byteLength,
      usage: GPUBufferUsageObj.STORAGE | GPUBufferUsageObj.COPY_DST
    });
    const outputBuf = device.createBuffer({
      size: resultByteLength,
      usage: GPUBufferUsageObj.STORAGE | GPUBufferUsageObj.COPY_SRC
    });
    const readbackBuf = device.createBuffer({
      size: resultByteLength,
      usage: GPUBufferUsageObj.MAP_READ | GPUBufferUsageObj.COPY_DST
    });
    buffersToDestroy.push(uniformBuf, queryBuf, matrixBuf, outputBuf, readbackBuf);

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: queryBuf } },
        { binding: 2, resource: { buffer: matrixBuf } },
        { binding: 3, resource: { buffer: outputBuf } }
      ]
    });

    const workgroups = Math.ceil((candidateCount + 1) / WORKGROUP_SIZE);
    const t0 = performance.now();
    device.queue.writeBuffer(uniformBuf, 0, paramsArray);
    device.queue.writeBuffer(queryBuf, 0, queryVec);
    device.queue.writeBuffer(matrixBuf, 0, candidateMatrix);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups, 1, 1);
    pass.end();
    encoder.copyBufferToBuffer(outputBuf, 0, readbackBuf, 0, resultByteLength);
    device.queue.submit([encoder.finish()]);

    await readbackBuf.mapAsync(GPUMapModeObj.READ);
    const gpuDurationMs = performance.now() - t0;

    const validationError = await device.popErrorScope();
    if (validationError) {
      readbackBuf.unmap();
      if (state.capabilities.webgpu) {
        state.capabilities.webgpu.status = 'Supported (shader validation error)';
        state.capabilities.webgpu.detail = validationError.message;
      }
      return null;
    }

    const mapped = new Int32Array(readbackBuf.getMappedRange().slice(0));
    readbackBuf.unmap();

    return {
      dots: mapped.slice(0, candidateCount),
      cNorms: mapped.slice(candidateCount, candidateCount * 2),
      qNorm: mapped[candidateCount * 2],
      iterChecksums: mapped.slice(candidateCount * 2 + 1),
      gpuDurationMs,
      coldSetupMs,
      reused,
      workgroups
    };
  } finally {
    for (const buf of buffersToDestroy) {
      try {
        buf.destroy();
      } catch {
        // Ignore cleanup errors on lost devices
      }
    }
  }
}

/** @param {number} iterations */
async function runWebGpuEmbeddingPass(iterations) {
  if (!state.gpuAdapter) return null;
  try {
    const { dims, candidateCount, queryVec, candidateMatrix } = getEmbeddingBuffers();
    const res = await dispatchWebGpuMatrix(dims, candidateCount, queryVec, candidateMatrix, iterations);
    if (!res) return null;
    if (state.capabilities.webgpu) {
      state.capabilities.webgpu.status = 'Supported + Benchmarked';
      state.capabilities.webgpu.detail = `Persistent GPUDevice (${formatMs(res.coldSetupMs)} ms cold compile, ${res.workgroups} workgroup(s) @64 threads; JS post-processing included in durationMs)`;
    }
    return scoreEmbeddingFromArrays(
      iterations,
      res.qNorm,
      res.dots,
      res.cNorms,
      res.gpuDurationMs,
      res.coldSetupMs
    );
  } catch (err) {
    if (state.capabilities.webgpu) {
      state.capabilities.webgpu.detail = `GPU run skipped: ${err instanceof Error ? err.message : String(err)}`;
    }
    return null;
  }
}

/**
 * Run a persistent-device WebGPU vs. Wasm CPU scale sweep across N = 16, 256, 2048, 8192 candidates.
 */
async function runWebGpuScaleSweep() {
  dom.btnGpuSweep.disabled = true;
  dom.gpuSweepCard.hidden = false;
  clearChildren(dom.gpuSweepTbody);

  try {
    if (!state.wasmRunner) {
      await probeCapabilities();
    }
    const gpuAvailable = Boolean(state.gpuAdapter);
    dom.gpuSweepBadge.textContent = gpuAvailable ? 'Running sweep...' : 'WebGPU unavailable (CPU baseline only)';
    dom.gpuSweepBadge.className = gpuAvailable ? 'badge badge-warn' : 'badge badge-neutral';

    let crossoverN = null;
    let gpuColdMs = null;

    for (const candidateCount of SWEEP_CANDIDATE_COUNTS) {
      const { dims, queryVec, candidateMatrix, payloadBytes } = buildScaledEmbeddingBuffers(candidateCount, 256);
      const workgroups = Math.ceil((candidateCount + 1) / WORKGROUP_SIZE);

      // Measure Wasm CPU dot_i32 across all N candidates (chunked into linear memory)
      const cpuStart = performance.now();
      let cpuAcc = 0;
      if (state.wasmRunner) {
        const { memory, dot_i32 } = state.wasmRunner;
        const i32View = new Int32Array(memory.buffer);
        const qPtr = 0;
        const cPtr = 4096;
        i32View.set(queryVec, qPtr >> 2);
        for (let c = 0; c < candidateCount; c++) {
          const offset = c * dims;
          for (let d = 0; d < dims; d++) {
            i32View[(cPtr >> 2) + d] = candidateMatrix[offset + d];
          }
          cpuAcc ^= dot_i32(qPtr, cPtr, dims);
        }
      } else {
        for (let c = 0; c < candidateCount; c++) {
          cpuAcc ^= dotI32Js(queryVec, 0, candidateMatrix, c * dims, dims);
        }
      }
      const cpuMs = Math.max(0.001, Number((performance.now() - cpuStart).toFixed(3)));

      /** @type {number | null} */
      let gpuMs = null;
      let gpuMatchNote = 'WebGPU not exposed';
      if (gpuAvailable) {
        const gpuRes = await dispatchWebGpuMatrix(dims, candidateCount, queryVec, candidateMatrix, 1);
        if (gpuRes) {
          gpuColdMs = gpuRes.coldSetupMs;
          gpuMs = Math.max(0.001, Number(gpuRes.gpuDurationMs.toFixed(3)));
          // Verify parity on first candidate dot product
          const firstDotRef = dotI32Js(queryVec, 0, candidateMatrix, 0, dims);
          const parityOk = gpuRes.dots[0] === firstDotRef;
          if (!parityOk) {
            gpuMatchNote = 'Parity mismatch';
          } else if (gpuMs < cpuMs) {
            const speedup = (cpuMs / gpuMs).toFixed(2);
            gpuMatchNote = `WebGPU ${speedup}x faster`;
            if (crossoverN === null) crossoverN = candidateCount;
          } else {
            const ratio = (gpuMs / cpuMs).toFixed(2);
            gpuMatchNote = `Wasm CPU ${ratio}x faster (mapAsync overhead)`;
          }
        }
      }

      if (cpuAcc === Number.MAX_SAFE_INTEGER) {
        console.debug(cpuAcc);
      }

      const tr = el('tr');
      tr.appendChild(el('td', 'mono-cell', candidateCount.toLocaleString()));
      tr.appendChild(el('td', 'mono-cell', `${(payloadBytes / 1024).toFixed(1)} KiB`));
      tr.appendChild(el('td', 'mono-cell', `${workgroups} wg (${workgroups * WORKGROUP_SIZE} threads)`));
      tr.appendChild(el('td', 'mono-cell', `${formatMs(cpuMs)} ms`));
      tr.appendChild(el('td', 'mono-cell', gpuMs !== null ? `${formatMs(gpuMs)} ms` : '—'));
      tr.appendChild(el('td', 'mono-cell', gpuMatchNote));
      dom.gpuSweepTbody.appendChild(tr);
    }

    if (!gpuAvailable) {
      dom.gpuSweepBadge.textContent = 'WebGPU unavailable';
      dom.gpuSweepBadge.className = 'badge badge-neutral';
      dom.gpuSweepSummary.textContent =
        'navigator.gpu is not exposed in this browser. Recorded Wasm CPU sweep timings across N=16..8,192 candidates; run in a WebGPU-capable browser to measure the persistent-device GPU crossover.';
    } else if (crossoverN !== null) {
      dom.gpuSweepBadge.textContent = `GPU crossover at N=${crossoverN.toLocaleString()}`;
      dom.gpuSweepBadge.className = 'badge badge-ok';
      dom.gpuSweepSummary.textContent =
        `Persistent GPUDevice reused across sweep (one-time cold device + WGSL compile: ${formatMs(gpuColdMs)} ms). Small batches lose to command-queue + mapAsync readback; WebGPU overtook Wasm CPU starting at N=${crossoverN.toLocaleString()} candidates.`;
    } else {
      dom.gpuSweepBadge.textContent = 'CPU faster through N=8,192';
      dom.gpuSweepBadge.className = 'badge badge-warn';
      dom.gpuSweepSummary.textContent =
        `Persistent GPUDevice reused across sweep (one-time cold device + WGSL compile: ${formatMs(gpuColdMs)} ms). Buffer upload + mapAsync readback exceeded Wasm CPU compute through N=8,192 on this adapter.`;
    }
  } catch (err) {
    dom.gpuSweepBadge.textContent = 'Sweep error';
    dom.gpuSweepBadge.className = 'badge badge-danger';
    dom.gpuSweepSummary.textContent = err instanceof Error ? err.message : String(err);
  } finally {
    dom.btnGpuSweep.disabled = false;
  }
}

/**
 * Execute a real WebNN MLGraph (matmul + relu) via navigator.ml.createContext().
 */
async function runWebNnGraphPass() {
  const ml = /** @type {any} */ (navigator).ml;
  const MLGraphBuilderCtor = g.MLGraphBuilder;
  if (!ml || typeof ml.createContext !== 'function' || typeof MLGraphBuilderCtor !== 'function') {
    setFallbackBadge(dom.badgeWebNnFallback, 'Fallback: WebNN not exposed', 'neutral');
    return;
  }

  dom.btnWebNn.disabled = true;
  dom.aiRuntimeCard.hidden = false;
  dom.aiRuntimeTitle.textContent = 'WebNN Live Graph Execution (16x64 x 64x16 matmul + relu)';
  dom.aiRuntimeMeta.textContent = 'Building and compiling WebNN MLGraph...';
  dom.aiRuntimeText.textContent = '';

  try {
    const setupStart = performance.now();
    const context = await ml.createContext({ deviceType: 'cpu' }).catch(() => ml.createContext());
    const builder = new MLGraphBuilderCtor(context);
    const aDesc = { dataType: 'float32', shape: [16, 64] };
    const bDesc = { dataType: 'float32', shape: [64, 16] };
    const inputA = builder.input('a', aDesc);
    const inputB = builder.input('b', bDesc);
    const mm = builder.matmul(inputA, inputB);
    const out = builder.relu(mm);
    const graph = await builder.build({ out });
    const coldSetupMs = Math.max(0.001, Number((performance.now() - setupStart).toFixed(3)));

    const aData = new Float32Array(16 * 64);
    const bData = new Float32Array(64 * 16);
    for (let i = 0; i < aData.length; i++) aData[i] = ((i % 13) - 6) * 0.1;
    for (let i = 0; i < bData.length; i++) bData[i] = ((i % 7) - 3) * 0.1;

    const t0 = performance.now();
    /** @type {Float32Array} */
    let outValues;
    if (typeof context.createTensor === 'function' && typeof context.dispatch === 'function') {
      const aTensor = await context.createTensor({ ...aDesc, writable: true });
      const bTensor = await context.createTensor({ ...bDesc, writable: true });
      const outTensor = await context.createTensor({ dataType: 'float32', shape: [16, 16], readable: true });
      context.writeTensor(aTensor, aData);
      context.writeTensor(bTensor, bData);
      context.dispatch(graph, { a: aTensor, b: bTensor }, { out: outTensor });
      const rawBuf = await context.readTensor(outTensor);
      outValues = new Float32Array(rawBuf);
      aTensor.destroy?.();
      bTensor.destroy?.();
      outTensor.destroy?.();
    } else {
      const outBuf = new Float32Array(16 * 16);
      const res = await context.compute(graph, { a: aData, b: bData }, { out: outBuf });
      outValues = res?.outputs?.out || outBuf;
    }
    const durationMs = Math.max(0.001, Number((performance.now() - t0).toFixed(3)));
    const coldTotalMs = Number((coldSetupMs + durationMs).toFixed(3));
    const nonZero = outValues.filter((v) => v > 0).length;

    dom.aiRuntimeMeta.textContent =
      `Cold Setup (createContext + build): ${formatMs(coldSetupMs)} ms | Warm Compute: ${formatMs(durationMs)} ms | Cold Total: ${formatMs(coldTotalMs)} ms [${classifyNielsenThreshold(coldTotalMs)}] | Active ReLU outputs: ${nonZero}/${outValues.length}`;
    dom.aiRuntimeText.textContent =
      `First 8 output activations: [${Array.from(outValues.slice(0, 8)).map((v) => v.toFixed(3)).join(', ')}]`;

    if (state.capabilities.webnn) {
      state.capabilities.webnn.status = 'Supported + Benchmarked';
      state.capabilities.webnn.detail = `Executed matmul+relu MLGraph (${formatMs(coldSetupMs)} ms cold, ${formatMs(durationMs)} ms warm)`;
    }
    setFallbackBadge(dom.badgeWebNnFallback, `WebNN ran (${formatMs(durationMs)} ms warm)`, 'ok');
    renderProbeCards();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    dom.aiRuntimeMeta.textContent = 'WebNN execution failed — falling back to Wasm / JS CPU';
    dom.aiRuntimeText.textContent = msg;
    setFallbackBadge(dom.badgeWebNnFallback, 'Fallback: WebNN runtime error', 'warn');
  } finally {
    dom.btnWebNn.disabled = false;
  }
}

/**
 * Execute Chrome Built-in LanguageModel via .create() + .promptStreaming() measuring TTFT & tokens/sec.
 */
async function runChromeLanguageModel() {
  const promptApi = g.LanguageModel || g.ai?.languageModel;
  if (!promptApi) {
    setFallbackBadge(dom.badgePromptFallback, 'Fallback: LanguageModel not exposed', 'neutral');
    return;
  }

  dom.btnPromptApi.disabled = true;
  dom.aiRuntimeCard.hidden = false;
  dom.aiRuntimeTitle.textContent = 'Chrome Built-in LanguageModel (Streaming TTFT & Tokens/sec)';
  dom.aiRuntimeMeta.textContent = 'Creating on-device LanguageModel session...';
  dom.aiRuntimeText.textContent = '';

  /** @type {any} */
  let session = null;
  try {
    const docs = getTriageDocuments().slice(0, 4);
    const promptText = `Classify the highest-severity latency bottleneck in one sentence:\n${docs.map((d) => `${d.id}: ${d.text}`).join('\n')}`;

    const setupStart = performance.now();
    session = await promptApi.create();
    const coldSetupMs = Math.max(0.001, Number((performance.now() - setupStart).toFixed(3)));

    const inferStart = performance.now();
    /** @type {number | null} */
    let ttftMs = null;
    let outputText = '';
    let chunkCount = 0;

    if (typeof session.promptStreaming === 'function') {
      const stream = session.promptStreaming(promptText);
      for await (const chunk of stream) {
        if (ttftMs === null) {
          ttftMs = Math.max(0.001, Number((performance.now() - inferStart).toFixed(3)));
        }
        const str = String(chunk);
        // Handle both incremental delta chunks and cumulative string chunks
        outputText = str.startsWith(outputText) && outputText.length > 0 ? str : outputText + str;
        chunkCount++;
        dom.aiRuntimeText.textContent = outputText;
      }
    } else {
      outputText = String(await session.prompt(promptText));
      ttftMs = Math.max(0.001, Number((performance.now() - inferStart).toFixed(3)));
      chunkCount = 1;
      dom.aiRuntimeText.textContent = outputText;
    }

    const totalInferMs = Math.max(0.001, Number((performance.now() - inferStart).toFixed(3)));
    const coldTotalMs = Number((coldSetupMs + totalInferMs).toFixed(3));
    const estTokens = Math.max(1, Math.round(outputText.trim().split(/\s+/).length * 1.3));
    const tokensPerSec = Number(((estTokens / totalInferMs) * 1000).toFixed(1));

    dom.aiRuntimeMeta.textContent =
      `Cold Setup (create): ${formatMs(coldSetupMs)} ms | TTFT: ${formatMs(ttftMs)} ms | Total Decode: ${formatMs(totalInferMs)} ms | Cold Total: ${formatMs(coldTotalMs)} ms [${classifyNielsenThreshold(coldTotalMs)}] | Est. ~${tokensPerSec} tok/s (${chunkCount} chunks)`;

    if (state.capabilities.promptApi) {
      state.capabilities.promptApi.status = 'Supported + Benchmarked';
      state.capabilities.promptApi.detail = `TTFT ${formatMs(ttftMs)} ms, decode ${formatMs(totalInferMs)} ms (~${tokensPerSec} tok/s)`;
    }
    setFallbackBadge(dom.badgePromptFallback, `LanguageModel TTFT ${formatMs(ttftMs)} ms`, 'ok');
    renderProbeCards();
  } catch (err) {
    dom.aiRuntimeMeta.textContent = 'LanguageModel invocation failed';
    dom.aiRuntimeText.textContent = err instanceof Error ? err.message : String(err);
    setFallbackBadge(dom.badgePromptFallback, 'Fallback: LanguageModel invocation error', 'warn');
  } finally {
    session?.destroy?.();
    dom.btnPromptApi.disabled = false;
  }
}

/**
 * Execute Chrome Built-in Summarizer API without polluting active non-triage workload tables.
 */
async function runChromeSummarizer() {
  const summarizerApi = g.Summarizer || g.ai?.summarizer;
  if (!summarizerApi) {
    setFallbackBadge(dom.badgeSummarizerFallback, 'Fallback: Summarizer not exposed', 'neutral');
    return;
  }

  dom.btnSummarizer.disabled = true;
  dom.aiRuntimeCard.hidden = false;
  dom.aiRuntimeTitle.textContent = 'Chrome Built-in Summarizer Output (doc-triage-2k)';
  dom.aiRuntimeMeta.textContent = 'Creating Summarizer session...';
  dom.aiRuntimeText.textContent = '';

  /** @type {any} */
  let session = null;
  try {
    const docs = getTriageDocuments();
    const corpusText = docs.map((d) => `${d.id}: ${d.text}`).join('\n');
    const setupStart = performance.now();
    session = await summarizerApi.create({
      type: 'tldr',
      format: 'plain-text',
      length: 'short'
    });
    const coldSetupMs = Math.max(0.001, Number((performance.now() - setupStart).toFixed(3)));
    const t0 = performance.now();
    const summaryText = String(await session.summarize(corpusText));
    const durationMs = Math.max(0.001, Number((performance.now() - t0).toFixed(3)));
    const coldTotalMs = Number((coldSetupMs + durationMs).toFixed(3));

    dom.aiRuntimeMeta.textContent =
      `Input: ${corpusText.length} chars | Cold Setup: ${formatMs(coldSetupMs)} ms | Summarize: ${formatMs(durationMs)} ms | Cold Total: ${formatMs(coldTotalMs)} ms [${classifyNielsenThreshold(coldTotalMs)}] | Output: ${summaryText.length} chars`;
    dom.aiRuntimeText.textContent = summaryText;

    if (state.capabilities.summarizerApi) {
      state.capabilities.summarizerApi.status = 'Supported + Benchmarked';
    }
    setFallbackBadge(dom.badgeSummarizerFallback, `Summarizer ${formatMs(durationMs)} ms`, 'ok');

    // Only append into results table if the active workload matches doc-triage-2k (avoid mixing workloads)
    if (dom.workloadSelect.value === 'doc-triage-2k') {
      state.results = [
        ...state.results.filter((r) => r.backend !== 'chrome-summarizer'),
        {
          workloadId: 'doc-triage-2k',
          backend: 'chrome-summarizer',
          iterations: 1,
          durationMs,
          coldSetupMs,
          payloadBytes: corpusText.length,
          opsPerSecond: Math.round((1000 / durationMs) * 100) / 100,
          checksum: 'non-deterministic',
          resultSummary: {
            primaryMetricName: 'summaryCharCount',
            primaryMetricValue: summaryText.length,
            matchedItems: docs.length,
            topLabel: 'chrome-summarizer',
            topScore: summaryText.length
          }
        }
      ];
      updateProfileInspector();
    }
    renderProbeCards();
  } catch (err) {
    dom.aiRuntimeMeta.textContent = 'Summarizer invocation failed';
    dom.aiRuntimeText.textContent = err instanceof Error ? err.message : String(err);
    setFallbackBadge(dom.badgeSummarizerFallback, 'Fallback: Summarizer error', 'warn');
  } finally {
    session?.destroy?.();
    dom.btnSummarizer.disabled = false;
  }
}

/**
 * @param {string} workloadId
 * @param {number} iterations
 * @param {boolean} uploadFullPayload
 * @returns {Promise<BenchmarkRunResult>}
 */
async function runEdgeBaseline(workloadId, iterations, uploadFullPayload) {
  const url = '/api/edge-baseline';
  const reqPayload = uploadFullPayload
    ? { workloadId, iterations, payload: serializeWorkloadPayload(workloadId) }
    : { workloadId, iterations };
  const serializedReq = JSON.stringify(reqPayload);
  const uploadPayloadBytes = new TextEncoder().encode(serializedReq).byteLength;

  const t0 = performance.now();
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: serializedReq
  });
  const body = await response.json();
  const clientRttMs = Math.max(0.001, Number((performance.now() - t0).toFixed(3)));

  appendWireEvent({
    timestamp: new Date().toISOString(),
    request: {
      method: 'POST',
      path: url,
      uploadMode: uploadFullPayload ? 'full-payload' : 'id-only',
      uploadBytes: uploadPayloadBytes,
      workloadId,
      iterations
    },
    response: {
      status: response.status,
      clientObservedRttMs: clientRttMs,
      headers: {
        'x-edge-colo': response.headers.get('x-edge-colo'),
        'x-edge-compute-ms': response.headers.get('x-edge-compute-ms'),
        'x-edge-upload-mode': response.headers.get('x-edge-upload-mode'),
        'x-edge-upload-bytes': response.headers.get('x-edge-upload-bytes'),
        'content-type': response.headers.get('content-type')
      },
      body
    }
  });

  if (!response.ok) {
    throw new Error(body?.error || `HTTP ${response.status}`);
  }

  return {
    workloadId: body.workloadId,
    backend: 'edge-worker-rtt',
    iterations: body.iterations,
    durationMs: clientRttMs,
    edgeComputeMs: body.edgeComputeMs,
    edgeComputeClamped: Boolean(body.edgeComputeClamped),
    uploadPayloadBytes: Number(body.requestPayloadBytes || uploadPayloadBytes),
    uploadMode: String(body.uploadMode || (uploadFullPayload ? 'full-payload' : 'id-only')),
    payloadBytes: body.responsePayloadBytes,
    colo: body.colo,
    opsPerSecond: Math.round((body.iterations / (clientRttMs / 1000)) * 100) / 100,
    checksum: body.checksum,
    resultSummary: body.resultSummary
  };
}

/** @param {BenchProfileSummary} profile */
function renderResults(profile) {
  const { summary, consistency, results } = profile;

  // Parity badge
  if (results.length === 0) {
    dom.parityBadge.textContent = 'Awaiting benchmark run';
    dom.parityBadge.className = 'badge badge-neutral';
  } else if (consistency.allChecksumsMatch && consistency.workloadsVerified > 0) {
    dom.parityBadge.textContent = `Checksum Parity Verified (${consistency.workloadsVerified} workload)`;
    dom.parityBadge.className = 'badge badge-ok';
  } else if (consistency.allChecksumsMatch) {
    dom.parityBadge.textContent = 'Single backend recorded (run race for cross-backend parity)';
    dom.parityBadge.className = 'badge badge-neutral';
  } else {
    dom.parityBadge.textContent = `Checksum Mismatch (${consistency.mismatches.length})`;
    dom.parityBadge.className = 'badge badge-danger';
  }

  // KPI strip
  clearChildren(dom.kpiStrip);
  const edgeComputeSub = summary.edgeComputeClamped
    ? 'Edge CPU: clamped (<1ms on CF Workers)'
    : summary.edgeComputeMs !== null
      ? `Edge CPU: ${formatMs(summary.edgeComputeMs)} ms`
      : 'Pending';

  const kpis = [
    {
      label: 'Fastest Local (Warm / Cold Total)',
      value:
        summary.fastestLocalDurationMs !== null
          ? `${formatMs(summary.fastestLocalDurationMs)} / ${formatMs(summary.fastestLocalColdTotalMs)} ms`
          : '—',
      sub: summary.fastestLocalBackend
        ? `${summary.fastestLocalBackend} · ${summary.nielsenThresholds.localColdTier}`
        : 'Run race to measure'
    },
    {
      label: 'Wasm vs JS Speedup',
      value: summary.wasmSpeedupVsJs !== null ? `${summary.wasmSpeedupVsJs}x` : '—',
      sub: summary.jsBaselineMs !== null ? `JS baseline: ${formatMs(summary.jsBaselineMs)} ms` : 'Pending'
    },
    {
      label: 'Edge Worker RTT',
      value: summary.edgeRoundTripMs !== null ? `${formatMs(summary.edgeRoundTripMs)} ms` : '—',
      sub: `${edgeComputeSub} · ${summary.nielsenThresholds.edgeTier}`
    },
    {
      label: 'Network + Framing RTT',
      value: summary.networkOverheadMs !== null ? `${formatMs(summary.networkOverheadMs)} ms` : '—',
      sub:
        summary.coldSetupErasesLocalWin
          ? 'Falsified: cold setup exceeds Edge RTT'
          : summary.localColdVsEdgeSpeedup === null
            ? 'Pending'
            : summary.localColdVsEdgeSpeedup >= 1
              ? `Local cold-total is ${summary.localColdVsEdgeSpeedup}x faster`
              : `Edge RTT is ${(1 / summary.localColdVsEdgeSpeedup).toFixed(2)}x faster`
    }
  ];

  for (const item of kpis) {
    const card = el('div', 'kpi-card');
    card.appendChild(el('div', 'kpi-label', item.label));
    card.appendChild(el('div', 'kpi-value', item.value));
    card.appendChild(el('div', 'kpi-sub', item.sub));
    dom.kpiStrip.appendChild(card);
  }

  // Bar Chart with Cold Setup + Warm Compute + Nielsen Thresholds
  clearChildren(dom.chartContainer);
  if (results.length === 0) {
    dom.chartContainer.appendChild(
      el('p', 'empty-state', 'Click Run Local vs. Edge Race to chart cold setup, warm compute, and Edge RTT.')
    );
  } else {
    const legend = el('div', 'chart-legend');
    const items = [
      ['swatch-cold', 'Cold Setup (ms)'],
      ['swatch-local', 'Warm Local Compute (ms)'],
      ['swatch-edge-cpu', 'Edge Compute (unclamped)'],
      ['swatch-network', 'Network + Framing RTT (ms)']
    ];
    for (const [swatchClass, label] of items) {
      const span = el('span', 'legend-item');
      span.appendChild(el('span', `legend-swatch ${swatchClass}`));
      span.appendChild(document.createTextNode(label));
      legend.appendChild(span);
    }
    dom.chartContainer.appendChild(legend);

    const nielsenStrip = el('div', 'nielsen-strip');
    nielsenStrip.appendChild(el('span', 'nielsen-pill', 'Nielsen thresholds: <=100ms instant · <=1,000ms flow'));
    nielsenStrip.appendChild(el('span', 'nielsen-pill', `Local cold total: ${summary.nielsenThresholds.localColdTier}`));
    nielsenStrip.appendChild(el('span', 'nielsen-pill', `Edge RTT: ${summary.nielsenThresholds.edgeTier}`));
    dom.chartContainer.appendChild(nielsenStrip);

    const totals = results.map((r) =>
      r.backend === 'edge-worker-rtt' ? r.durationMs : r.durationMs + (r.coldSetupMs ?? 0)
    );
    const maxMs = Math.max(...totals, 10);

    for (const run of results) {
      const row = el('div', 'bar-row');
      const labelText = run.colo ? `${run.backend} (${run.colo})` : run.backend;
      row.appendChild(el('span', 'bar-label', labelText));

      const track = el('div', 'bar-track');
      if (run.backend === 'edge-worker-rtt') {
        const edgeCpu = run.edgeComputeClamped ? 0 : Math.min(run.durationMs, run.edgeComputeMs || 0);
        const netMs = Math.max(0, run.durationMs - edgeCpu);
        if (edgeCpu > 0) {
          const cpuSeg = el('div', 'bar-segment-edge-cpu');
          cpuSeg.style.inlineSize = `${Math.max(1, (edgeCpu / maxMs) * 100).toFixed(2)}%`;
          track.appendChild(cpuSeg);
        }
        const netSeg = el('div', 'bar-segment-network');
        netSeg.style.inlineSize = `${Math.max(1.5, (netMs / maxMs) * 100).toFixed(2)}%`;
        track.appendChild(netSeg);
      } else {
        const coldMs = run.coldSetupMs ?? 0;
        if (coldMs > 0) {
          const coldSeg = el('div', 'bar-segment-cold');
          coldSeg.style.inlineSize = `${Math.max(1, (coldMs / maxMs) * 100).toFixed(2)}%`;
          track.appendChild(coldSeg);
        }
        const warmSeg = el('div', 'bar-segment-local');
        warmSeg.style.inlineSize = `${Math.max(1.5, (run.durationMs / maxMs) * 100).toFixed(2)}%`;
        track.appendChild(warmSeg);
      }

      // Visual 100ms Nielsen threshold marker when within chart scale
      if (maxMs >= 100) {
        const mark = el('div', 'bar-threshold-mark');
        mark.style.insetInlineStart = `${Math.min(100, (100 / maxMs) * 100).toFixed(2)}%`;
        mark.title = 'Nielsen 100 ms instant-interaction threshold';
        track.appendChild(mark);
      }

      row.appendChild(track);
      const totalLabel =
        run.backend === 'edge-worker-rtt'
          ? `${formatMs(run.durationMs)} ms`
          : run.coldSetupMs
            ? `${formatMs(run.durationMs)} + ${formatMs(run.coldSetupMs)} ms`
            : `${formatMs(run.durationMs)} ms`;
      row.appendChild(el('span', 'bar-metric', totalLabel));
      dom.chartContainer.appendChild(row);
    }

    const activeWorkload = dom.workloadSelect.value;
    if (state.gpuAdapter && activeWorkload !== 'embedding-cosine-4k') {
      dom.chartContainer.appendChild(
        el(
          'p',
          'empty-state',
          'Note: WebGPU compute pass targets embedding-cosine-4k and the N=16..8,192 Scale Sweep; text/JSON parsing workloads run on JS CPU, Wasm, and Edge.'
        )
      );
    }

    dom.chartContainer.appendChild(el('p', 'empty-state', summary.verdict));
  }

  // Table
  clearChildren(dom.resultsTbody);
  if (results.length === 0) {
    const tr = el('tr');
    const td = /** @type {HTMLTableCellElement} */ (el('td', 'table-empty', 'No execution rows recorded yet.'));
    td.colSpan = 10;
    tr.appendChild(td);
    dom.resultsTbody.appendChild(tr);
    return;
  }

  const mismatchSet = new Set(consistency.mismatches.map((m) => `${m.workloadId}:${m.backend}`));

  for (const run of results) {
    const tr = el('tr');
    const backendLabel = run.colo ? `${run.backend} [${run.colo}]` : run.backend;
    tr.appendChild(el('td', 'mono-cell', backendLabel));
    tr.appendChild(el('td', 'mono-cell col-hide-sm', run.workloadId));
    tr.appendChild(el('td', 'mono-cell col-hide-sm', String(run.iterations)));
    tr.appendChild(el('td', 'mono-cell', formatMs(run.durationMs)));
    tr.appendChild(el('td', 'mono-cell', formatMs(run.coldSetupMs)));

    const coldTotal =
      run.backend === 'edge-worker-rtt'
        ? run.durationMs
        : run.durationMs + (run.coldSetupMs ?? 0);
    tr.appendChild(el('td', 'mono-cell', formatMs(coldTotal)));

    const computeCell =
      run.backend === 'edge-worker-rtt'
        ? run.edgeComputeClamped
          ? 'clamped (<1ms CF)'
          : `${formatMs(run.edgeComputeMs)} ms`
        : `${run.opsPerSecond.toLocaleString()} ops/s`;
    tr.appendChild(el('td', 'mono-cell col-hide-sm', computeCell));

    const payloadDesc =
      run.backend === 'wasm-i32' && state.wasmRunner
        ? `${state.wasmRunner.wasmBytesLength} B .wasm`
        : run.backend === 'edge-worker-rtt'
          ? `↑${(run.uploadPayloadBytes || 0).toLocaleString()}B / ↓${(run.payloadBytes || 0).toLocaleString()}B`
          : `${BENCH_WORKLOADS[run.workloadId]?.payloadBytes.toLocaleString() || 0} B local`;
    tr.appendChild(el('td', 'mono-cell', payloadDesc));
    tr.appendChild(el('td', 'mono-cell', run.checksum || 'n/a'));

    const parityTd = el('td');
    if (run.backend === 'chrome-summarizer' || run.checksum === 'non-deterministic') {
      parityTd.appendChild(el('span', 'badge badge-neutral', 'Text model'));
    } else if (mismatchSet.has(`${run.workloadId}:${run.backend}`)) {
      parityTd.appendChild(el('span', 'badge badge-danger', 'Mismatch'));
    } else {
      parityTd.appendChild(el('span', 'badge badge-ok', 'Match'));
    }
    tr.appendChild(parityTd);

    dom.resultsTbody.appendChild(tr);
  }
}

function updateProfileInspector() {
  const profile = summarizeBenchProfile({
    userAgent: navigator.userAgent,
    capabilities: state.capabilities,
    results: state.results
  });
  state.lastProfile = profile;
  highlightElement(dom.jsonProfileCode, JSON.stringify(profile, null, 2), 'json');
  renderResults(profile);
}

/** @param {number} [overrideIterations] */
async function runRace(overrideIterations) {
  if (state.isRunning) return;
  state.isRunning = true;
  dom.btnRace.disabled = true;
  dom.btnProbe.disabled = true;

  try {
    if (!state.wasmRunner) {
      await probeCapabilities();
    }

    const workloadId = dom.workloadSelect.value;
    const rawIter = overrideIterations ?? (Number(dom.iterationsInput.value) || 40);
    const iterations = Math.max(1, Math.min(500, Math.floor(rawIter)));
    if (overrideIterations === undefined) {
      dom.iterationsInput.value = String(iterations);
    }
    const uploadFullPayload = dom.uploadPayloadToggle.checked;

    /** @type {BenchmarkRunResult[]} */
    const runRows = [];

    // 1. JS CPU baseline
    runRows.push(runJsCpuWorkload(workloadId, iterations));

    // 2. Compiled Wasm dot_i32 linear memory
    if (state.wasmRunner) {
      runRows.push(state.wasmRunner.runWorkload(workloadId, iterations));
      if (state.capabilities.wasm) {
        state.capabilities.wasm.status = 'Supported + Benchmarked';
      }
    }

    // 3. Persistent-device WebGPU WGSL Compute (on embedding-cosine-4k when adapter is exposed)
    if (state.gpuAdapter && workloadId === 'embedding-cosine-4k') {
      const gpuResult = await runWebGpuEmbeddingPass(iterations);
      if (gpuResult) {
        runRows.push(gpuResult);
      }
    }

    // 4. Live Cloudflare Edge Worker HTTP baseline (with full-payload upload toggle)
    try {
      const edgeResult = await runEdgeBaseline(workloadId, iterations, uploadFullPayload);
      runRows.push(edgeResult);
    } catch (err) {
      appendWireEvent({
        timestamp: new Date().toISOString(),
        error: `POST /api/edge-baseline failed: ${err instanceof Error ? err.message : String(err)}`
      });
    }

    state.results = runRows;
    renderProbeCards();
    updateProfileInspector();
  } finally {
    state.isRunning = false;
    dom.btnRace.disabled = false;
    dom.btnProbe.disabled = false;
  }
}

function exportJsonProfile() {
  if (!state.lastProfile) updateProfileInspector();
  const blob = new Blob([JSON.stringify(state.lastProfile, null, 2)], {
    type: 'application/json'
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `local-first-bench-${Date.now()}.json`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

async function copyJsonProfile() {
  if (!state.lastProfile) updateProfileInspector();
  const payload = JSON.stringify(state.lastProfile, null, 2);
  if (!navigator.clipboard || typeof navigator.clipboard.writeText !== 'function') {
    dom.btnCopyJson.textContent = 'Clipboard unavailable';
    setTimeout(() => {
      dom.btnCopyJson.textContent = 'Copy JSON Profile';
    }, 1800);
    return;
  }
  try {
    await navigator.clipboard.writeText(payload);
    dom.btnCopyJson.textContent = 'Copied';
  } catch {
    dom.btnCopyJson.textContent = 'Blocked by iframe policy';
  }
  setTimeout(() => {
    dom.btnCopyJson.textContent = 'Copy JSON Profile';
  }, 1800);
}

async function fetchInitialWorkloads() {
  try {
    const t0 = performance.now();
    const res = await fetch('/api/workloads');
    const data = await res.json();
    const rttMs = Math.max(0.001, Number((performance.now() - t0).toFixed(3)));
    state.workloadsMeta = data;
    appendWireEvent({
      timestamp: new Date().toISOString(),
      request: { method: 'GET', path: '/api/workloads' },
      response: {
        status: res.status,
        clientObservedRttMs: rttMs,
        colo: data.colo,
        wasmModuleBytes: data.wasmModuleBytes,
        workloadIds: Array.isArray(data.workloads) ? data.workloads.map((/** @type {{ id: string }} */ w) => w.id) : []
      }
    });
  } catch {
    state.workloadsMeta = { workloads: getPublicWorkloads() };
  }
}

async function bootstrap() {
  initEmbedBridge();
  highlightStaticCodeBlocks();
  renderKernelInspector();
  updateWorkloadDescription();

  dom.workloadSelect.addEventListener('change', () => {
    updateWorkloadDescription();
    // Clear stale results from previous workload so incompatible workloads never mix
    state.results = [];
    updateProfileInspector();
  });
  dom.uploadPayloadToggle.addEventListener('change', updateUploadHint);
  dom.btnProbe.addEventListener('click', () => void probeCapabilities());
  dom.btnRace.addEventListener('click', () => void runRace());
  dom.btnGpuSweep.addEventListener('click', () => void runWebGpuScaleSweep());
  dom.btnExport.addEventListener('click', exportJsonProfile);
  dom.btnPromptApi.addEventListener('click', () => void runChromeLanguageModel());
  dom.btnWebNn.addEventListener('click', () => void runWebNnGraphPass());
  dom.btnSummarizer.addEventListener('click', () => void runChromeSummarizer());
  dom.btnCopyJson.addEventListener('click', () => void copyJsonProfile());

  await Promise.all([probeCapabilities(), fetchInitialWorkloads()]);
  // Auto-run a lightweight initial benchmark pass so visitors immediately see live numbers
  await runRace(10);
}

void bootstrap();
