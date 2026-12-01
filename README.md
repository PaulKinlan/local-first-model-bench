# local-first-model-bench

Browser capability probe and deterministic compute benchmark racing local JavaScript CPU, dynamically compiled WebAssembly linear memory (`dot_i32`), optional WebGPU WGSL compute, optional Chrome Built-in Summarizer API, and a Cloudflare Edge Worker HTTP baseline.

## References

- Motivating essays: [Latency](https://aifoc.us/latency/), [On-Device](https://aifoc.us/on-device/)
- Specifications: [WebGPU API](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API), [Summarizer API](https://developer.mozilla.org/en-US/docs/Web/API/Summarizer), [WebAssembly](https://developer.mozilla.org/en-US/docs/Web/Assembly)

## Architecture

- `public/lib/bench-suite.js` (+ `.d.ts`): Isomorphic pure benchmark suite exporting `BENCH_WORKLOADS` (`doc-triage-2k`, `embedding-cosine-4k`, `json-extract-batch`), `buildWasmDotModule()`, `runJsCpuWorkload()`, `instantiateWasmDotRunner()`, `scoreEmbeddingFromArrays()`, and `summarizeBenchProfile()`.
- `src/worker.ts`: Cloudflare Worker entry point serving static assets on `/` with explicit `Content-Security-Policy` (`'wasm-unsafe-eval'` + `frame-ancestors`), `GET /api/workloads`, and `POST /api/edge-baseline` executing the same deterministic workload at the edge.
- `public/index.html`, `public/styles.css`, `public/app.js`: Zero-`innerHTML` browser harness probing `WebGPU`, `WebNN`, `Prompt API`, `Summarizer API`, and `WebAssembly`, running local vs. edge latency races, and exporting portable JSON telemetry profiles.

## Verification

```sh
npm run check
```

Runs `tsc --noEmit`, `node --test tests/*.test.mjs`, and `npx wrangler deploy --dry-run`.

## Local Development & Deployment

```sh
npm run dev
npm run deploy
```
