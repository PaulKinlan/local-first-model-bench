import {
  WORKLOAD_IDS,
  buildWasmDotModule,
  getPublicWorkloads,
  getWorkloadById,
  runJsCpuWorkload
} from '../public/lib/bench-suite.js';

const CONTENT_SECURITY_POLICY = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval'",
  "style-src 'self' https://fonts.googleapis.com",
  "font-src 'self' https://fonts.gstatic.com",
  "img-src 'self' data:",
  "connect-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'self'",
  "frame-ancestors 'self' https://aifoc.us https://*.aifoc.us http://localhost:* http://127.0.0.1:*"
].join('; ') + ';';

const TEXT_ENCODER = new TextEncoder();
const MAX_REQUEST_BYTES = 512 * 1024;

function applySecurityHeaders(headers: Headers): void {
  headers.set('Content-Security-Policy', CONTENT_SECURITY_POLICY);
  headers.set('X-Content-Type-Options', 'nosniff');
  headers.set('Referrer-Policy', 'strict-origin-when-cross-origin');
  headers.delete('X-Frame-Options');
}

function jsonResponse(payload: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  const headers = new Headers({
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store'
  });
  applySecurityHeaders(headers);
  if (extraHeaders) {
    for (const [k, v] of Object.entries(extraHeaders)) {
      headers.set(k, v);
    }
  }
  return new Response(JSON.stringify(payload, null, 2), { status, headers });
}

function getEdgeColo(request: Request): string {
  const cf = request.cf as { colo?: unknown } | undefined;
  return typeof cf?.colo === 'string' && cf.colo.length > 0 ? cf.colo : 'DEV';
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const colo = getEdgeColo(request);

    if (url.pathname === '/api/workloads') {
      if (request.method !== 'GET') {
        return jsonResponse({ error: 'Method not allowed. Use GET.' }, 405, { Allow: 'GET' });
      }
      const wasmBytes = buildWasmDotModule();
      return jsonResponse({
        serverRuntime: 'cloudflare-workers',
        colo,
        timestamp: new Date().toISOString(),
        wasmModuleBytes: wasmBytes.byteLength,
        workloads: getPublicWorkloads()
      });
    }

    if (url.pathname === '/api/edge-baseline') {
      if (request.method !== 'POST') {
        return jsonResponse({ error: 'Method not allowed. Use POST.' }, 405, { Allow: 'POST' });
      }

      const rawText = await request.text();
      const requestPayloadBytes = TEXT_ENCODER.encode(rawText).byteLength;
      if (requestPayloadBytes > MAX_REQUEST_BYTES) {
        return jsonResponse(
          { error: `Request payload exceeds ${MAX_REQUEST_BYTES} byte limit.` },
          413
        );
      }

      let body: { workloadId?: unknown; iterations?: unknown; payload?: unknown };
      try {
        body = JSON.parse(rawText) as { workloadId?: unknown; iterations?: unknown; payload?: unknown };
      } catch {
        return jsonResponse({ error: 'Invalid JSON request body.' }, 400);
      }

      const workloadId = typeof body?.workloadId === 'string' ? body.workloadId : 'embedding-cosine-4k';
      if (!WORKLOAD_IDS.includes(workloadId)) {
        return jsonResponse(
          {
            error: `Unknown workloadId "${workloadId}".`,
            allowedWorkloads: WORKLOAD_IDS
          },
          400
        );
      }

      const requestedIterations =
        body?.iterations !== undefined && body?.iterations !== null ? Number(body.iterations) : undefined;
      if (requestedIterations !== undefined && (!Number.isFinite(requestedIterations) || requestedIterations < 1)) {
        return jsonResponse({ error: 'Field "iterations" must be a positive finite number.' }, 400);
      }

      const uploadMode = body?.payload !== undefined && body?.payload !== null ? 'full-payload' : 'id-only';
      const workload = getWorkloadById(workloadId);
      const t0 = performance.now();
      const result = runJsCpuWorkload(workloadId, requestedIterations);
      const t1 = performance.now();
      const rawDeltaMs = t1 - t0;
      const edgeComputeClamped = rawDeltaMs === 0;
      const edgeComputeMs = edgeComputeClamped
        ? 0.001
        : Math.max(result.durationMs, Number(Math.max(0.001, rawDeltaMs).toFixed(3)));

      const basePayload = {
        serverRuntime: 'cloudflare-workers',
        colo,
        timestamp: new Date().toISOString(),
        workloadId: result.workloadId,
        backend: 'edge-worker-rtt',
        uploadMode,
        requestPayloadBytes,
        iterations: result.iterations,
        edgeComputeMs,
        edgeComputeClamped,
        workloadPayloadBytes: workload.payloadBytes,
        responsePayloadBytes: 0,
        opsPerSecond: edgeComputeClamped ? 0 : result.opsPerSecond,
        checksum: result.checksum,
        resultSummary: result.resultSummary,
        timingNote: edgeComputeClamped
          ? 'Cloudflare Workers freezes performance.now() during synchronous JS execution without I/O (clamped to 0ms / <1ms); client-side fetch duration reflects full upload + framing + Worker round-trip latency.'
          : 'Measured synchronous edge execution duration alongside full client-side HTTP round-trip latency.'
      };

      // Converge exact UTF-8 byte length of the serialized response body.
      let serializedBody = JSON.stringify(basePayload, null, 2);
      for (let pass = 0; pass < 4; pass++) {
        const byteLen = TEXT_ENCODER.encode(serializedBody).byteLength;
        if (byteLen === basePayload.responsePayloadBytes) break;
        basePayload.responsePayloadBytes = byteLen;
        serializedBody = JSON.stringify(basePayload, null, 2);
      }

      const headers = new Headers({
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
        'X-Edge-Colo': colo,
        'X-Edge-Compute-Ms': edgeComputeClamped ? '0 (clamped)' : String(edgeComputeMs),
        'X-Edge-Upload-Mode': uploadMode,
        'X-Edge-Upload-Bytes': String(requestPayloadBytes)
      });
      applySecurityHeaders(headers);

      console.log(
        JSON.stringify({
          event: 'edge-baseline',
          workloadId: result.workloadId,
          uploadMode,
          requestPayloadBytes,
          iterations: result.iterations,
          edgeComputeMs,
          edgeComputeClamped,
          colo,
          checksum: result.checksum
        })
      );

      return new Response(serializedBody, { status: 200, headers });
    }

    if (url.pathname.startsWith('/api/')) {
      return jsonResponse({ error: `Unknown API endpoint: ${url.pathname}` }, 404);
    }

    // Serve static assets (including GET /, /index.html, /styles.css, /app.js, /lib/*) with explicit no-cache + CSP.
    const assetResponse = await env.ASSETS.fetch(request);
    const headers = new Headers(assetResponse.headers);
    const ct = headers.get('Content-Type') || '';
    if ((url.pathname === '/' || url.pathname.endsWith('.html')) && ct && !ct.toLowerCase().includes('charset=')) {
      headers.set('Content-Type', 'text/html; charset=utf-8');
    }
    headers.set('Cache-Control', 'no-cache');
    applySecurityHeaders(headers);
    return new Response(assetResponse.body, {
      status: assetResponse.status,
      statusText: assetResponse.statusText,
      headers
    });
  }
} satisfies ExportedHandler<Env>;
