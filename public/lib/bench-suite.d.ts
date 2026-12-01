export interface WorkloadSummary {
  primaryMetricName: string;
  primaryMetricValue: number;
  matchedItems: number;
  topLabel: string;
  topScore: number;
}

export interface BenchmarkRunResult {
  workloadId: string;
  backend: string;
  iterations: number;
  durationMs: number;
  coldSetupMs?: number | null;
  edgeComputeMs?: number | null;
  payloadBytes?: number | null;
  colo?: string | null;
  opsPerSecond: number;
  checksum: string;
  resultSummary: WorkloadSummary | null;
}

export interface PublicWorkloadDescriptor {
  id: string;
  label: string;
  kind: string;
  description: string;
  defaultIterations: number;
  vectorDims: number;
  itemCount: number;
  payloadBytes: number;
  samplePreview: unknown;
}

export interface CapabilityProbeEntry {
  supported?: boolean;
  status?: string;
  detail?: string;
}

export interface BenchProfileSummary {
  schemaVersion: string;
  generatedAt: string;
  userAgent: string;
  capabilities: {
    webgpu: Required<CapabilityProbeEntry>;
    webnn: Required<CapabilityProbeEntry>;
    promptApi: Required<CapabilityProbeEntry>;
    summarizerApi: Required<CapabilityProbeEntry>;
    wasm: Required<CapabilityProbeEntry>;
    supportedCount: number;
    totalProbed: number;
  };
  results: BenchmarkRunResult[];
  consistency: {
    allChecksumsMatch: boolean;
    workloadsVerified: number;
    mismatches: Array<{
      workloadId: string;
      backend: string;
      expectedChecksum: string;
      actualChecksum: string;
    }>;
  };
  summary: {
    totalRuns: number;
    localRuns: number;
    edgeRuns: number;
    fastestLocalBackend: string | null;
    fastestLocalDurationMs: number | null;
    jsBaselineMs: number | null;
    wasmSpeedupVsJs: number | null;
    edgeRoundTripMs: number | null;
    edgeComputeMs: number | null;
    networkOverheadMs: number | null;
    localVsEdgeSpeedup: number | null;
    verdict: string;
  };
}

export const WORKLOAD_IDS: readonly string[];
export const BENCH_WORKLOADS: Readonly<Record<string, PublicWorkloadDescriptor & { data: unknown }>>;

export function fnv1a32(input: string): number;
export function buildWasmDotModule(): Uint8Array;
export function dotI32Js(
  arrA: Int32Array,
  offsetA: number,
  arrB: Int32Array,
  offsetB: number,
  len: number
): number;
export function getWorkloadById(workloadId: string): PublicWorkloadDescriptor & { data: unknown };
export function getPublicWorkloads(): PublicWorkloadDescriptor[];
export function getEmbeddingBuffers(): {
  dims: number;
  candidateCount: number;
  queryVec: Int32Array;
  candidateMatrix: Int32Array;
};
export function getTriageDocuments(): Array<{ id: string; text: string }>;
export function runJsCpuWorkload(workloadId: string, iterations?: number): BenchmarkRunResult;
export function instantiateWasmDotRunner(): Promise<{
  wasmBytesLength: number;
  coldSetupMs: number;
  dot_i32: (ptrA: number, ptrB: number, len: number) => number;
  memory: WebAssembly.Memory;
  runWorkload: (workloadId: string, iterations?: number) => BenchmarkRunResult;
}>;
export function scoreEmbeddingFromArrays(
  iterations: number,
  qNorm: number,
  dots: Int32Array,
  cNorms: Int32Array,
  durationMs: number,
  coldSetupMs?: number | null
): BenchmarkRunResult;
export function summarizeBenchProfile(input?: {
  userAgent?: string;
  capabilities?: Record<string, CapabilityProbeEntry>;
  results?: Array<Partial<BenchmarkRunResult>>;
}): BenchProfileSummary;
