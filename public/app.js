import {
  BENCH_WORKLOADS,
  buildWasmDotModule,
  getEmbeddingBuffers,
  getPublicWorkloads,
  getTriageDocuments,
  instantiateWasmDotRunner,
  runJsCpuWorkload,
  scoreEmbeddingFromArrays,
  summarizeBenchProfile
} from '/lib/bench-suite.js';
import { highlightElement } from '/lib/syntax-highlight.js';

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

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.candidateCount + 1u) {
    return;
  }

  var finalAcc: i32 = 0;
  var finalNorm: i32 = 0;

  for (var iter: u32 = 0u; iter < params.iterations; iter = iter + 1u) {
    if (idx == params.candidateCount) {
      var qAcc: i32 = 0;
      for (var d: u32 = 0u; d < params.dims; d = d + 1u) {
        let q = queryVec[d];
        qAcc = qAcc + (q * q);
      }
      finalAcc = qAcc;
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
    }
  }

  if (idx == params.candidateCount) {
    results[params.candidateCount * 2u] = finalAcc;
  } else {
    results[idx] = finalAcc;
    results[params.candidateCount + idx] = finalNorm;
  }
}
`;

const state = {
  capabilities: {},
  gpuAdapter: null,
  wasmRunner: null,
  results: [],
  wireEvents: [],
  workloadsMeta: null,
  lastProfile: null,
  isRunning: false
};

const dom = {
  btnProbe: document.getElementById('btn-probe'),
  btnRace: document.getElementById('btn-race'),
  btnExport: document.getElementById('btn-export'),
  btnSummarizer: document.getElementById('btn-summarizer'),
  btnCopyJson: document.getElementById('btn-copy-json'),
  workloadSelect: document.getElementById('workload-select'),
  iterationsInput: document.getElementById('iterations-input'),
  workloadDescription: document.getElementById('workload-description'),
  probeSummaryBadge: document.getElementById('probe-summary-badge'),
  probeGrid: document.getElementById('probe-grid'),
  parityBadge: document.getElementById('parity-badge'),
  kpiStrip: document.getElementById('kpi-strip'),
  chartContainer: document.getElementById('chart-container'),
  resultsTbody: document.getElementById('results-tbody'),
  summarizerCard: document.getElementById('summarizer-output-card'),
  summarizerMeta: document.getElementById('summarizer-meta'),
  summarizerText: document.getElementById('summarizer-text'),
  jsonProfileCode: document.getElementById('json-profile-code'),
  wireLogCode: document.getElementById('wire-log-code'),
  kernelSourceCode: document.getElementById('kernel-source-code')
};

function clearChildren(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function formatMs(val) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return '—';
  const n = Number(val);
  return n < 10 ? n.toFixed(3) : n.toFixed(2);
}

function appendWireEvent(entry) {
  state.wireEvents.unshift(entry);
  if (state.wireEvents.length > 8) state.wireEvents.length = 8;
  highlightElement(dom.wireLogCode, JSON.stringify(state.wireEvents, null, 2), 'json');
}

function highlightStaticCodeBlocks() {
  const blocks = document.querySelectorAll('pre.blueprint-code code');
  for (const codeEl of blocks) {
    highlightElement(codeEl, codeEl.textContent, codeEl.dataset.lang || 'auto');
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
    '// Equivalent WebGPU WGSL Compute Kernel (used when WebGPU adapter is exposed):',
    WGSL_EMBEDDING_SHADER.trim()
  ].join('\n');

  highlightElement(dom.kernelSourceCode, text, 'wgsl');
}

function updateWorkloadDescription() {
  const id = dom.workloadSelect.value;
  const w = BENCH_WORKLOADS[id];
  if (!w) return;
  dom.iterationsInput.value = String(w.defaultIterations);
  dom.workloadDescription.textContent =
    `${w.description} Payload size: ${w.payloadBytes.toLocaleString()} bytes across ${w.itemCount} items (${w.vectorDims} vector dims).`;
}

async function probeCapabilities() {
  const probes = {};

  // 1. WebGPU
  try {
    if ('gpu' in navigator && navigator.gpu && typeof navigator.gpu.requestAdapter === 'function') {
      const adapter = await navigator.gpu.requestAdapter();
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
  const hasWebNn = 'ml' in navigator && Boolean(navigator.ml);
  probes.webnn = {
    supported: hasWebNn,
    status: hasWebNn ? 'Supported' : 'Not exposed in this browser',
    expr: "'ml' in navigator",
    detail: hasWebNn
      ? `navigator.ml exposed (createContext: ${typeof navigator.ml.createContext === 'function'})`
      : 'navigator.ml is not defined in this runtime'
  };

  // 3. Chrome Prompt API
  try {
    const promptApi = globalThis.LanguageModel || globalThis.ai?.languageModel;
    if (promptApi) {
      let availability = 'exposed';
      if (typeof promptApi.availability === 'function') {
        availability = await promptApi.availability();
      } else if (typeof promptApi.capabilities === 'function') {
        const cap = await promptApi.capabilities();
        availability = cap?.available || 'exposed';
      }
      const usable = availability === 'available' || availability === 'readily';
      probes.promptApi = {
        supported: usable || availability === 'downloadable' || availability === 'after-download',
        status: usable ? 'Supported' : `Exposed (${availability})`,
        expr: 'window.LanguageModel || window.ai?.languageModel',
        detail: `availability() returned "${availability}"`
      };
    } else {
      probes.promptApi = {
        supported: false,
        status: 'Not exposed in this browser',
        expr: 'window.LanguageModel || window.ai?.languageModel',
        detail: 'Neither global LanguageModel nor window.ai.languageModel found'
      };
    }
  } catch (err) {
    probes.promptApi = {
      supported: false,
      status: 'Not exposed in this browser',
      expr: 'window.LanguageModel || window.ai?.languageModel',
      detail: err instanceof Error ? err.message : String(err)
    };
  }

  // 4. Chrome Summarizer API
  try {
    const summarizerApi = globalThis.Summarizer || globalThis.ai?.summarizer;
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
        expr: 'window.Summarizer || window.ai?.summarizer',
        detail: `availability() returned "${availability}"`
      };
      dom.btnSummarizer.disabled = !ready;
    } else {
      probes.summarizerApi = {
        supported: false,
        ready: false,
        status: 'Not exposed in this browser',
        expr: 'window.Summarizer || window.ai?.summarizer',
        detail: 'Neither global Summarizer nor window.ai.summarizer found'
      };
      dom.btnSummarizer.disabled = true;
    }
  } catch (err) {
    probes.summarizerApi = {
      supported: false,
      ready: false,
      status: 'Not exposed in this browser',
      expr: 'window.Summarizer || window.ai?.summarizer',
      detail: err instanceof Error ? err.message : String(err)
    };
    dom.btnSummarizer.disabled = true;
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
        detail: `Validated ${state.wasmRunner.wasmBytesLength}-byte module (4 linear memory pages / 256 KiB)`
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

function badgeClassForStatus(supported, status) {
  if (supported && status.includes('Benchmarked')) return 'badge badge-ok';
  if (supported && status.startsWith('Supported')) return 'badge badge-ok';
  if (status.startsWith('Exposed')) return 'badge badge-warn';
  return 'badge badge-neutral';
}

function renderProbeCards() {
  const entries = [
    ['WebGPU', state.capabilities.webgpu],
    ['WebNN', state.capabilities.webnn],
    ['Chrome Prompt API', state.capabilities.promptApi],
    ['Chrome Summarizer API', state.capabilities.summarizerApi],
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
    head.appendChild(el('span', badgeClassForStatus(probe.supported, probe.status), probe.status));

    const expr = el('div', 'probe-expr', probe.expr);
    const detail = el('p', 'probe-detail', probe.detail);

    card.appendChild(head);
    card.appendChild(expr);
    card.appendChild(detail);
    dom.probeGrid.appendChild(card);
  }

  dom.probeSummaryBadge.textContent = `${supportedCount} of ${entries.length} capabilities exposed`;
  dom.probeSummaryBadge.className = supportedCount >= 2 ? 'badge badge-ok' : 'badge badge-warn';
}

async function runWebGpuEmbeddingPass(iterations) {
  if (!state.gpuAdapter) return null;
  let device = null;
  const buffersToDestroy = [];

  try {
    const setupStart = performance.now();
    device = await state.gpuAdapter.requestDevice();
    device.pushErrorScope('validation');

    const { dims, candidateCount, queryVec, candidateMatrix } = getEmbeddingBuffers();
    const paramsArray = new Uint32Array([dims, candidateCount, iterations, 0]);
    const resultWordCount = candidateCount * 2 + 1;
    const resultByteLength = resultWordCount * 4;

    const uniformBuf = device.createBuffer({
      size: paramsArray.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    const queryBuf = device.createBuffer({
      size: queryVec.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    const matrixBuf = device.createBuffer({
      size: candidateMatrix.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    const outputBuf = device.createBuffer({
      size: resultByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    });
    const readbackBuf = device.createBuffer({
      size: resultByteLength,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });
    buffersToDestroy.push(uniformBuf, queryBuf, matrixBuf, outputBuf, readbackBuf);

    const shaderModule = device.createShaderModule({ code: WGSL_EMBEDDING_SHADER });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: shaderModule, entryPoint: 'main' }
    });

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: queryBuf } },
        { binding: 2, resource: { buffer: matrixBuf } },
        { binding: 3, resource: { buffer: outputBuf } }
      ]
    });
    const coldSetupMs = performance.now() - setupStart;

    const t0 = performance.now();
    device.queue.writeBuffer(uniformBuf, 0, paramsArray);
    device.queue.writeBuffer(queryBuf, 0, queryVec);
    device.queue.writeBuffer(matrixBuf, 0, candidateMatrix);

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    encoder.copyBufferToBuffer(outputBuf, 0, readbackBuf, 0, resultByteLength);
    device.queue.submit([encoder.finish()]);

    await readbackBuf.mapAsync(GPUMapMode.READ);
    const durationMs = performance.now() - t0;

    const validationError = await device.popErrorScope();
    if (validationError) {
      readbackBuf.unmap();
      state.capabilities.webgpu.status = 'Supported (shader validation error)';
      state.capabilities.webgpu.detail = validationError.message;
      return null;
    }

    const mapped = new Int32Array(readbackBuf.getMappedRange().slice(0));
    readbackBuf.unmap();

    const dots = mapped.slice(0, candidateCount);
    const cNorms = mapped.slice(candidateCount, candidateCount * 2);
    const qNorm = mapped[candidateCount * 2];

    state.capabilities.webgpu.status = 'Supported + Benchmarked';
    return scoreEmbeddingFromArrays(iterations, qNorm, dots, cNorms, durationMs, coldSetupMs);
  } catch (err) {
    state.capabilities.webgpu.detail = `GPU run skipped: ${err instanceof Error ? err.message : String(err)}`;
    return null;
  } finally {
    for (const buf of buffersToDestroy) {
      try {
        buf.destroy();
      } catch {
        // Ignore cleanup errors on lost devices
      }
    }
    if (device) {
      try {
        device.destroy();
      } catch {
        // Ignore
      }
    }
  }
}

async function runEdgeBaseline(workloadId, iterations) {
  const url = '/api/edge-baseline';
  const reqPayload = { workloadId, iterations };
  const t0 = performance.now();
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(reqPayload)
  });
  const body = await response.json();
  const clientRttMs = Math.max(0.001, Number((performance.now() - t0).toFixed(3)));

  appendWireEvent({
    timestamp: new Date().toISOString(),
    request: { method: 'POST', path: url, body: reqPayload },
    response: {
      status: response.status,
      clientObservedRttMs: clientRttMs,
      headers: {
        'x-edge-colo': response.headers.get('x-edge-colo'),
        'x-edge-compute-ms': response.headers.get('x-edge-compute-ms'),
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
    payloadBytes: body.responsePayloadBytes,
    colo: body.colo,
    opsPerSecond: Math.round((body.iterations / (clientRttMs / 1000)) * 100) / 100,
    checksum: body.checksum,
    resultSummary: body.resultSummary
  };
}

function renderResults(profile) {
  const { summary, consistency, results } = profile;

  // Parity badge
  if (results.length === 0) {
    dom.parityBadge.textContent = 'Awaiting benchmark run';
    dom.parityBadge.className = 'badge badge-neutral';
  } else if (consistency.allChecksumsMatch) {
    dom.parityBadge.textContent = `Checksum Parity Verified (${consistency.workloadsVerified} workload)`;
    dom.parityBadge.className = 'badge badge-ok';
  } else {
    dom.parityBadge.textContent = `Checksum Mismatch (${consistency.mismatches.length})`;
    dom.parityBadge.className = 'badge badge-danger';
  }

  // KPI strip
  clearChildren(dom.kpiStrip);
  const kpis = [
    {
      label: 'Fastest Local',
      value: summary.fastestLocalDurationMs !== null ? `${formatMs(summary.fastestLocalDurationMs)} ms` : '—',
      sub: summary.fastestLocalBackend || 'Run race to measure'
    },
    {
      label: 'Wasm vs JS Speedup',
      value: summary.wasmSpeedupVsJs !== null ? `${summary.wasmSpeedupVsJs}x` : '—',
      sub: summary.jsBaselineMs !== null ? `JS baseline: ${formatMs(summary.jsBaselineMs)} ms` : 'Pending'
    },
    {
      label: 'Edge Worker RTT',
      value: summary.edgeRoundTripMs !== null ? `${formatMs(summary.edgeRoundTripMs)} ms` : '—',
      sub: summary.edgeComputeMs !== null ? `Edge compute: ${formatMs(summary.edgeComputeMs)} ms` : 'Pending'
    },
    {
      label: 'Network + TLS Overhead',
      value: summary.networkOverheadMs !== null ? `${formatMs(summary.networkOverheadMs)} ms` : '—',
      sub:
        summary.localVsEdgeSpeedup === null
          ? 'Pending'
          : summary.localVsEdgeSpeedup >= 1
            ? `Local is ${summary.localVsEdgeSpeedup}x lower latency`
            : `Edge is ${(1 / summary.localVsEdgeSpeedup).toFixed(2)}x lower latency`
    }
  ];

  for (const item of kpis) {
    const card = el('div', 'kpi-card');
    card.appendChild(el('div', 'kpi-label', item.label));
    card.appendChild(el('div', 'kpi-value', item.value));
    card.appendChild(el('div', 'kpi-sub', item.sub));
    dom.kpiStrip.appendChild(card);
  }

  // Bar Chart
  clearChildren(dom.chartContainer);
  if (results.length === 0) {
    dom.chartContainer.appendChild(
      el('p', 'empty-state', 'Click Run Local Wasm vs. JS vs. Edge Worker Race to chart execution latency vs. Edge RTT.')
    );
  } else {
    const legend = el('div', 'chart-legend');
    const items = [
      ['swatch-local', 'Local Execution (ms)'],
      ['swatch-edge-cpu', 'Edge Worker Compute (ms)'],
      ['swatch-network', 'Network / TLS / Framing RTT (ms)']
    ];
    for (const [swatchClass, label] of items) {
      const span = el('span', 'legend-item');
      span.appendChild(el('span', `legend-swatch ${swatchClass}`));
      span.appendChild(document.createTextNode(label));
      legend.appendChild(span);
    }
    dom.chartContainer.appendChild(legend);

    const maxMs = Math.max(...results.map((r) => r.durationMs), 0.1);
    for (const run of results) {
      const row = el('div', 'bar-row');
      const labelText = run.colo ? `${run.backend} (${run.colo})` : run.backend;
      row.appendChild(el('span', 'bar-label', labelText));

      const track = el('div', 'bar-track');
      if (run.backend === 'edge-worker-rtt') {
        const edgeCpu = Math.min(run.durationMs, run.edgeComputeMs || 0);
        const netMs = Math.max(0, run.durationMs - edgeCpu);
        const cpuPct = Math.max(1, (edgeCpu / maxMs) * 100);
        const netPct = Math.max(0, (netMs / maxMs) * 100);
        const cpuSeg = el('div', 'bar-segment-edge-cpu');
        cpuSeg.style.inlineSize = `${cpuPct.toFixed(2)}%`;
        const netSeg = el('div', 'bar-segment-network');
        netSeg.style.inlineSize = `${netPct.toFixed(2)}%`;
        track.appendChild(cpuSeg);
        track.appendChild(netSeg);
      } else {
        const pct = Math.max(1.5, (run.durationMs / maxMs) * 100);
        const seg = el('div', 'bar-segment-local');
        seg.style.inlineSize = `${pct.toFixed(2)}%`;
        track.appendChild(seg);
      }
      row.appendChild(track);
      row.appendChild(el('span', 'bar-metric', `${formatMs(run.durationMs)} ms`));
      dom.chartContainer.appendChild(row);
    }
    dom.chartContainer.appendChild(el('p', 'empty-state', summary.verdict));
  }

  // Table
  clearChildren(dom.resultsTbody);
  if (results.length === 0) {
    const tr = el('tr');
    const td = el('td', 'table-empty', 'No execution rows recorded yet.');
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
    tr.appendChild(el('td', 'mono-cell', run.workloadId));
    tr.appendChild(el('td', 'mono-cell', String(run.iterations)));
    tr.appendChild(el('td', 'mono-cell', formatMs(run.durationMs)));

    const computeCell =
      run.backend === 'edge-worker-rtt'
        ? formatMs(run.edgeComputeMs)
        : formatMs(run.durationMs);
    tr.appendChild(el('td', 'mono-cell', computeCell));
    tr.appendChild(el('td', 'mono-cell', formatMs(run.coldSetupMs)));
    tr.appendChild(el('td', 'mono-cell', run.opsPerSecond.toLocaleString()));

    const payloadDesc =
      run.backend === 'wasm-i32' && state.wasmRunner
        ? `${state.wasmRunner.wasmBytesLength} B .wasm`
        : run.payloadBytes
          ? `${run.payloadBytes} B HTTP`
          : `${BENCH_WORKLOADS[run.workloadId]?.payloadBytes || 0} B local`;
    tr.appendChild(el('td', 'mono-cell', payloadDesc));
    tr.appendChild(el('td', 'mono-cell', run.checksum || 'n/a'));

    const parityTd = el('td');
    if (run.backend === 'chrome-summarizer') {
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

async function runRace() {
  if (state.isRunning) return;
  state.isRunning = true;
  dom.btnRace.disabled = true;
  dom.btnProbe.disabled = true;

  try {
    if (!state.wasmRunner) {
      await probeCapabilities();
    }

    const workloadId = dom.workloadSelect.value;
    const iterations = Math.max(1, Math.min(500, Math.floor(Number(dom.iterationsInput.value) || 40)));
    dom.iterationsInput.value = String(iterations);

    const runRows = [];

    // 1. JS CPU baseline
    const jsResult = runJsCpuWorkload(workloadId, iterations);
    runRows.push(jsResult);

    // 2. Compiled Wasm dot_i32 linear memory
    if (state.wasmRunner) {
      const wasmResult = state.wasmRunner.runWorkload(workloadId, iterations);
      runRows.push(wasmResult);
      state.capabilities.wasm.status = 'Supported + Benchmarked';
    }

    // 3. WebGPU WGSL Compute (when workload is embedding-cosine-4k and adapter is exposed)
    if (state.gpuAdapter && workloadId === 'embedding-cosine-4k') {
      const gpuResult = await runWebGpuEmbeddingPass(iterations);
      if (gpuResult) {
        runRows.push(gpuResult);
      }
    }

    // 4. Live Cloudflare Edge Worker HTTP baseline
    try {
      const edgeResult = await runEdgeBaseline(workloadId, iterations);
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

async function runChromeSummarizer() {
  const summarizerApi = globalThis.Summarizer || globalThis.ai?.summarizer;
  if (!summarizerApi) return;

  dom.btnSummarizer.disabled = true;
  let session = null;
  try {
    const docs = getTriageDocuments();
    const corpusText = docs.map((d) => `${d.id}: ${d.text}`).join('\n');
    const t0 = performance.now();
    session = await summarizerApi.create({
      type: 'tldr',
      format: 'plain-text',
      length: 'short'
    });
    const summaryText = await session.summarize(corpusText);
    const durationMs = Math.max(0.001, Number((performance.now() - t0).toFixed(3)));

    dom.summarizerCard.hidden = false;
    dom.summarizerMeta.textContent =
      `Input: ${corpusText.length} chars | Cold+Summarize Latency: ${formatMs(durationMs)} ms | Output: ${summaryText.length} chars`;
    dom.summarizerText.textContent = summaryText;

    state.capabilities.summarizerApi.status = 'Supported + Benchmarked';
    state.results = [
      ...state.results.filter((r) => r.backend !== 'chrome-summarizer'),
      {
        workloadId: 'doc-triage-2k',
        backend: 'chrome-summarizer',
        iterations: 1,
        durationMs,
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

    renderProbeCards();
    updateProfileInspector();
  } catch (err) {
    dom.summarizerCard.hidden = false;
    dom.summarizerMeta.textContent = 'Summarizer invocation failed';
    dom.summarizerText.textContent = err instanceof Error ? err.message : String(err);
  } finally {
    if (session && typeof session.destroy === 'function') {
      session.destroy();
    }
    dom.btnSummarizer.disabled = false;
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
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    await navigator.clipboard.writeText(payload);
    dom.btnCopyJson.textContent = 'Copied';
    setTimeout(() => {
      dom.btnCopyJson.textContent = 'Copy JSON Profile';
    }, 1500);
  }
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
        workloadIds: Array.isArray(data.workloads) ? data.workloads.map((w) => w.id) : []
      }
    });
  } catch {
    // Fallback cleanly to local descriptors if offline
    state.workloadsMeta = { workloads: getPublicWorkloads() };
  }
}

async function bootstrap() {
  highlightStaticCodeBlocks();
  renderKernelInspector();
  updateWorkloadDescription();

  dom.workloadSelect.addEventListener('change', updateWorkloadDescription);
  dom.btnProbe.addEventListener('click', () => void probeCapabilities());
  dom.btnRace.addEventListener('click', () => void runRace());
  dom.btnExport.addEventListener('click', exportJsonProfile);
  dom.btnSummarizer.addEventListener('click', () => void runChromeSummarizer());
  dom.btnCopyJson.addEventListener('click', () => void copyJsonProfile());

  await Promise.all([probeCapabilities(), fetchInitialWorkloads()]);
}

void bootstrap();
