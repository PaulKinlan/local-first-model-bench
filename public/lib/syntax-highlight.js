const JS_KEYWORDS = new Set([
  'async',
  'await',
  'break',
  'case',
  'catch',
  'class',
  'const',
  'continue',
  'default',
  'else',
  'export',
  'extends',
  'false',
  'for',
  'from',
  'function',
  'if',
  'import',
  'in',
  'let',
  'new',
  'null',
  'of',
  'return',
  'switch',
  'throw',
  'true',
  'try',
  'typeof',
  'undefined',
  'var',
  'while',
]);

const WGSL_KEYWORDS = new Set([
  'struct',
  'var',
  'let',
  'const',
  'fn',
  'if',
  'else',
  'for',
  'while',
  'loop',
  'return',
  'break',
  'continue',
  'uniform',
  'storage',
  'read',
  'read_write',
  'workgroup',
  'private',
]);

const WGSL_TYPES = new Set([
  'u32',
  'i32',
  'f32',
  'bool',
  'array',
  'vec2',
  'vec3',
  'vec4',
]);

function pushToken(tokens, type, value) {
  if (!value) return;
  const last = tokens[tokens.length - 1];
  if (last && last.type === type) {
    last.value += value;
  } else {
    tokens.push({ type, value });
  }
}

function readQuoted(src, start, quoteChar) {
  let i = start + 1;
  while (i < src.length) {
    const ch = src[i];
    if (ch === '\\') {
      i += Math.min(2, src.length - i);
      continue;
    }
    if (ch === quoteChar) {
      return i + 1;
    }
    if (quoteChar !== '`' && ch === '\n') {
      return i;
    }
    i += 1;
  }
  return src.length;
}

function tryTokenizeHtmlTag(src, start) {
  if (src[start] !== '<') return null;
  let i = start + 1;
  const isClosing = src[i] === '/';
  if (isClosing) i += 1;

  if (i >= src.length || !/[A-Za-z]/.test(src[i])) return null;
  while (i < src.length && /[A-Za-z0-9-]/.test(src[i])) i += 1;

  if (start > 0 && /[A-Za-z0-9_$]/.test(src[start - 1])) return null;

  const out = [];
  out.push({ type: 'tag', value: src.slice(start, i) });

  while (i < src.length) {
    const ch = src[i];
    if (ch === '\n' || ch === '\r') return null;
    if (ch === ' ' || ch === '\t') {
      const wsStart = i;
      while (i < src.length && (src[i] === ' ' || src[i] === '\t')) i += 1;
      out.push({ type: 'plain', value: src.slice(wsStart, i) });
      continue;
    }
    if (ch === '>') {
      out.push({ type: 'tag', value: '>' });
      return { end: i + 1, tokens: out };
    }
    if (ch === '/' && src[i + 1] === '>') {
      out.push({ type: 'tag', value: '/>' });
      return { end: i + 2, tokens: out };
    }
    if (!isClosing && /[A-Za-z_:]/.test(ch)) {
      const attrStart = i;
      while (i < src.length && /[A-Za-z0-9_.:-]/.test(src[i])) i += 1;
      out.push({ type: 'attr', value: src.slice(attrStart, i) });
      while (i < src.length && (src[i] === ' ' || src[i] === '\t')) {
        out.push({ type: 'plain', value: src[i] });
        i += 1;
      }
      if (src[i] === '=') {
        out.push({ type: 'plain', value: '=' });
        i += 1;
        while (i < src.length && (src[i] === ' ' || src[i] === '\t')) {
          out.push({ type: 'plain', value: src[i] });
          i += 1;
        }
        const valCh = src[i];
        if (valCh === '"' || valCh === "'") {
          const endStr = readQuoted(src, i, valCh);
          out.push({ type: 'str', value: src.slice(i, endStr) });
          i = endStr;
        } else {
          const valStart = i;
          while (i < src.length && /[A-Za-z0-9_.:/-]/.test(src[i])) i += 1;
          if (i === valStart) return null;
          out.push({ type: 'str', value: src.slice(valStart, i) });
        }
      }
      continue;
    }
    return null;
  }
  return null;
}

function tokenizeWgsl(src) {
  const tokens = [];
  let i = 0;

  while (i < src.length) {
    if (src[i] === '/' && src[i + 1] === '/') {
      const nl = src.indexOf('\n', i + 2);
      const end = nl === -1 ? src.length : nl;
      pushToken(tokens, 'cm', src.slice(i, end));
      i = end;
      continue;
    }

    if (src[i] === '"') {
      const end = readQuoted(src, i, '"');
      pushToken(tokens, 'str', src.slice(i, end));
      i = end;
      continue;
    }

    // WGSL attributes like @compute, @workgroup_size, @group, @binding, @builtin
    if (src[i] === '@') {
      const attrMatch = src.slice(i).match(/^@[A-Za-z_][A-Za-z0-9_]*/);
      if (attrMatch) {
        pushToken(tokens, 'attr', attrMatch[0]);
        i += attrMatch[0].length;
        continue;
      }
    }

    if (
      /[0-9]/.test(src[i]) &&
      (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1]))
    ) {
      const numMatch = src.slice(i).match(/^(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?[uif]?)/);
      if (numMatch) {
        pushToken(tokens, 'num', numMatch[0]);
        i += numMatch[0].length;
        continue;
      }
    }

    if (/[A-Za-z_]/.test(src[i])) {
      const wordMatch = src.slice(i).match(/^[A-Za-z_][A-Za-z0-9_]*/);
      if (wordMatch) {
        const word = wordMatch[0];
        const nextChar = src[i + word.length];
        if (WGSL_KEYWORDS.has(word)) {
          pushToken(tokens, 'kw', word);
        } else if (WGSL_TYPES.has(word)) {
          pushToken(tokens, 'tag', word);
        } else if (nextChar === '(') {
          pushToken(tokens, 'fn', word);
        } else {
          pushToken(tokens, 'plain', word);
        }
        i += word.length;
        continue;
      }
    }

    pushToken(tokens, 'plain', src[i]);
    i += 1;
  }

  return tokens;
}

function tokenizeJsAndMarkup(src) {
  const tokens = [];
  let i = 0;

  while (i < src.length) {
    if (src.startsWith('<!--', i)) {
      const close = src.indexOf('-->', i + 4);
      const end = close === -1 ? src.length : close + 3;
      pushToken(tokens, 'cm', src.slice(i, end));
      i = end;
      continue;
    }

    if (src[i] === '/' && src[i + 1] === '/') {
      const nl = src.indexOf('\n', i + 2);
      const end = nl === -1 ? src.length : nl;
      pushToken(tokens, 'cm', src.slice(i, end));
      i = end;
      continue;
    }

    if (src[i] === '/' && src[i + 1] === '*') {
      const close = src.indexOf('*/', i + 2);
      const end = close === -1 ? src.length : close + 2;
      pushToken(tokens, 'cm', src.slice(i, end));
      i = end;
      continue;
    }

    if (src[i] === '"' || src[i] === "'" || src[i] === '`') {
      const end = readQuoted(src, i, src[i]);
      pushToken(tokens, 'str', src.slice(i, end));
      i = end;
      continue;
    }

    if (src[i] === '<') {
      const parsedTag = tryTokenizeHtmlTag(src, i);
      if (parsedTag) {
        for (const t of parsedTag.tokens) {
          pushToken(tokens, t.type, t.value);
        }
        i = parsedTag.end;
        continue;
      }
      pushToken(tokens, 'plain', '<');
      i += 1;
      continue;
    }

    if (
      /[0-9]/.test(src[i]) &&
      (i === 0 || !/[A-Za-z0-9_$]/.test(src[i - 1]))
    ) {
      const numMatch = src.slice(i).match(/^(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)/);
      if (numMatch) {
        pushToken(tokens, 'num', numMatch[0]);
        i += numMatch[0].length;
        continue;
      }
    }

    if (/[A-Za-z_$]/.test(src[i])) {
      const idMatch = src.slice(i).match(/^[A-Za-z_$][A-Za-z0-9_$]*/);
      if (idMatch) {
        const word = idMatch[0];
        const nextChar = src[i + word.length];
        if (JS_KEYWORDS.has(word)) {
          pushToken(tokens, 'kw', word);
        } else if (nextChar === '(') {
          pushToken(tokens, 'fn', word);
        } else {
          pushToken(tokens, 'plain', word);
        }
        i += word.length;
        continue;
      }
    }

    pushToken(tokens, 'plain', src[i]);
    i += 1;
  }

  return tokens;
}

function tokenizeJson(src) {
  const tokens = [];
  let i = 0;

  while (i < src.length) {
    if (src[i] === '"') {
      const end = readQuoted(src, i, '"');
      const raw = src.slice(i, end);
      let j = end;
      while (j < src.length && (src[j] === ' ' || src[j] === '\t')) j += 1;
      if (src[j] === ':') {
        pushToken(tokens, 'key', raw);
      } else {
        const inner = raw.slice(1, -1);
        if (inner === 'Supported' || inner === 'Supported + Benchmarked') {
          pushToken(tokens, 'ok', raw);
        } else if (inner.startsWith('Not exposed') || inner.includes('error') || inner.includes('Mismatch')) {
          pushToken(tokens, 'deny', raw);
        } else {
          pushToken(tokens, 'str', raw);
        }
      }
      i = end;
      continue;
    }

    if (
      (src[i] === '-' && /[0-9]/.test(src[i + 1] || '')) ||
      /[0-9]/.test(src[i])
    ) {
      const numMatch = src.slice(i).match(/^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/);
      if (numMatch) {
        pushToken(tokens, 'num', numMatch[0]);
        i += numMatch[0].length;
        continue;
      }
    }

    if (/[a-z]/.test(src[i]) && (i === 0 || !/[A-Za-z0-9_]/.test(src[i - 1]))) {
      const kwMatch = src.slice(i).match(/^(?:true|false|null)\b/);
      if (kwMatch) {
        const val = kwMatch[0];
        if (val === 'true') {
          pushToken(tokens, 'ok', val);
        } else if (val === 'false') {
          pushToken(tokens, 'deny', val);
        } else {
          pushToken(tokens, 'kw', val);
        }
        i += val.length;
        continue;
      }
    }

    pushToken(tokens, 'plain', src[i]);
    i += 1;
  }

  return tokens;
}

export function detectLanguage(source) {
  const src = String(source ?? '');
  const trimmed = src.trim();
  if (!trimmed) return 'plain';

  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    try {
      JSON.parse(trimmed);
      return 'json';
    } catch {
      if (trimmed.startsWith('{') && /^\{\s*(?:"[^"]+"\s*:|\})/.test(trimmed)) {
        return 'json';
      }
    }
  }

  if (/@compute\b|@workgroup_size\b|@group\(\d+\)/.test(src)) {
    return 'wgsl';
  }

  if (
    /(?:^|\n)\s*(?:export\s|import\s|const\s|let\s|async\s|function\s|await\s|\/\/|<!--|<[A-Za-z][A-Za-z0-9-]*[\s>])/.test(
      src
    )
  ) {
    return 'js';
  }

  return 'plain';
}

/**
 * Tokenize source text losslessly for CSP-safe span-based highlighting.
 * @param {string} source
 * @param {"auto" | "wgsl" | "js" | "json" | "plain"} [language]
 * @returns {Array<{ type: string, value: string }>}
 */
export function tokenizeCode(source, language = 'auto') {
  const src = String(source ?? '');
  if (!src) return [];
  const lang = language === 'auto' ? detectLanguage(src) : language;
  if (lang === 'wgsl') return tokenizeWgsl(src);
  if (lang === 'json') return tokenizeJson(src);
  if (lang === 'js') return tokenizeJsAndMarkup(src);
  return [{ type: 'plain', value: src }];
}

/**
 * Highlight a <code> element in place using DocumentFragment and text nodes only.
 * @param {HTMLElement | null} codeEl
 * @param {string | null} [sourceText]
 * @param {"auto" | "wgsl" | "js" | "json" | "plain"} [language]
 */
export function highlightElement(codeEl, sourceText, language = 'auto') {
  if (!codeEl) return;
  const text =
    sourceText === undefined || sourceText === null
      ? codeEl.textContent ?? ''
      : String(sourceText);
  const effectiveLang =
    language === 'auto'
      ? codeEl.dataset?.lang || 'auto'
      : language;
  const tokens = tokenizeCode(text, effectiveLang);
  const doc = codeEl.ownerDocument;
  const fragment = doc.createDocumentFragment();

  for (const token of tokens) {
    if (token.type === 'plain') {
      fragment.appendChild(doc.createTextNode(token.value));
    } else {
      const span = doc.createElement('span');
      span.className = `hl-${token.type}`;
      span.textContent = token.value;
      fragment.appendChild(span);
    }
  }

  codeEl.replaceChildren(fragment);
  if (codeEl.dataset) {
    codeEl.dataset.highlighted = 'true';
  }
}
