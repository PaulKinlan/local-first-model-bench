import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  detectLanguage,
  highlightElement,
  tokenizeCode,
} from '../public/lib/syntax-highlight.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');

describe('CSP-safe syntax highlighter', () => {
  it('tokenizes WGSL compute shaders and Wasm hex headers losslessly', () => {
    const sample = [
      '// Compiled WebAssembly Binary (141 bytes)',
      'WASM_HEX = "00 61 73 6d"',
      '@compute @workgroup_size(32)',
      'fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
      '  var acc: i32 = 0;',
      '  for (var i: u32 = 0u; i < 64u; i = i + 1u) {',
      '    acc = acc + 1;',
      '  }',
      '}',
    ].join('\n');

    assert.equal(detectLanguage(sample), 'wgsl');
    const tokens = tokenizeCode(sample, 'wgsl');
    assert.equal(tokens.map((t) => t.value).join(''), sample);

    const types = new Set(tokens.map((t) => t.type));
    assert.ok(types.has('cm'));
    assert.ok(types.has('str'));
    assert.ok(types.has('attr'));
    assert.ok(types.has('kw'));
    assert.ok(types.has('tag'));
    assert.ok(types.has('fn'));
    assert.ok(types.has('num'));
  });

  it('tokenizes JS + HTML setup snippets losslessly without misparsing < comparisons', () => {
    const sample = [
      '<!-- 1. Page HTML Setup (public/index.html) -->',
      '<select id="workload-select" name="workloadId">',
      '  <option value="embedding-cosine-4k">embedding-cosine-4k</option>',
      '</select>',
      '// Comparison stays plain',
      'const faster = localMs < edgeMs && iterations >= 1;',
      'const res = await fetch("/api/edge-baseline", { method: "POST" });',
    ].join('\n');

    assert.equal(detectLanguage(sample), 'js');
    const tokens = tokenizeCode(sample, 'js');
    assert.equal(tokens.map((t) => t.value).join(''), sample);

    const types = new Set(tokens.map((t) => t.type));
    assert.ok(types.has('cm'));
    assert.ok(types.has('tag'));
    assert.ok(types.has('attr'));
    assert.ok(types.has('str'));
    assert.ok(types.has('kw'));
    assert.ok(types.has('num'));
    assert.ok(types.has('fn'));

    const edgeToken = tokens.find((t) => t.value.includes('edgeMs'));
    assert.equal(edgeToken?.type, 'plain');
  });

  it('tokenizes JSON telemetry profiles losslessly with ok and deny highlights', () => {
    const sample = JSON.stringify(
      {
        schemaVersion: '1.0.0',
        allChecksumsMatch: true,
        webgpu: { supported: true, status: 'Supported + Benchmarked' },
        webnn: { supported: false, status: 'Not exposed in this browser' },
        coldSetupMs: 1.42,
        colo: null,
      },
      null,
      2
    );

    assert.equal(detectLanguage(sample), 'json');
    const tokens = tokenizeCode(sample, 'json');
    assert.equal(tokens.map((t) => t.value).join(''), sample);

    assert.ok(tokens.some((t) => t.type === 'key' && t.value === '"schemaVersion"'));
    assert.ok(tokens.some((t) => t.type === 'ok' && t.value === 'true'));
    assert.ok(tokens.some((t) => t.type === 'ok' && t.value === '"Supported + Benchmarked"'));
    assert.ok(tokens.some((t) => t.type === 'deny' && t.value === 'false'));
    assert.ok(tokens.some((t) => t.type === 'deny' && t.value === '"Not exposed in this browser"'));
    assert.ok(tokens.some((t) => t.type === 'num' && t.value === '1.42'));
    assert.ok(tokens.some((t) => t.type === 'kw' && t.value === 'null'));
  });

  it('highlightElement renders tokens using DocumentFragment without innerHTML', () => {
    const rendered = [];
    const fakeDoc = {
      createDocumentFragment() {
        return {
          children: [],
          appendChild(node) {
            this.children.push(node);
            return node;
          },
        };
      },
      createTextNode(text) {
        return { nodeType: 3, textContent: text };
      },
      createElement(tag) {
        return { nodeType: 1, tagName: tag, className: '', textContent: '' };
      },
    };
    const fakeCodeEl = {
      textContent: '',
      dataset: { lang: 'json' },
      ownerDocument: fakeDoc,
      replaceChildren(fragment) {
        rendered.push(...fragment.children);
      },
    };

    const src = '{"ok": true, "ms": 4.2}';
    highlightElement(fakeCodeEl, src, 'json');
    assert.equal(fakeCodeEl.dataset.highlighted, 'true');
    assert.equal(rendered.map((n) => n.textContent).join(''), src);
    assert.ok(rendered.some((n) => n.className === 'hl-key' && n.textContent === '"ok"'));
    assert.ok(rendered.some((n) => n.className === 'hl-ok' && n.textContent === 'true'));
  });

  it('keeps all client and worker source files free of unsafe HTML/script sinks', () => {
    const files = [
      'public/app.js',
      'public/lib/bench-suite.js',
      'public/lib/syntax-highlight.js',
      'src/worker.ts',
    ];
    const sinkRe =
      /\b(innerHTML|outerHTML|insertAdjacentHTML|setHTMLUnsafe|createContextualFragment|document\.write|eval\s*\(|new\s+Function\s*\()|\bsrcdoc\s*=/;
    for (const rel of files) {
      const content = fs.readFileSync(path.join(root, rel), 'utf8');
      assert.equal(sinkRe.test(content), false, `Unsafe sink detected in ${rel}`);
    }
  });
});
